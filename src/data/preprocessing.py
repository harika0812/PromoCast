"""Reversible, row-count-preserving transformations for forecasting inputs."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Mapping

import pandas as pd

from .ingestion import DataValidationError, load_raw_datasets
from .validation import (
    JOIN_STATUS_COLUMN,
    JoinAudit,
    left_join_many_to_one,
    sales_outlier_review_flags,
    validate_datasets,
)


class OilMissingStrategy(str, Enum):
    """Supported handling of missing daily oil-price observations."""

    KEEP_MISSING_WITH_FLAG = "keep_missing_with_flag"


@dataclass(frozen=True)
class PreparedData:
    """Prepared forecasting tables plus separate source/diagnostic outputs."""

    train: pd.DataFrame
    test: pd.DataFrame
    transactions: pd.DataFrame
    holiday_features: pd.DataFrame
    quality_summary: pd.DataFrame
    join_audit: pd.DataFrame
    sales_review_flags: pd.Series


def _map_holiday_rows_to_stores(
    holidays_events: pd.DataFrame,
    stores: pd.DataFrame,
) -> pd.DataFrame:
    """Map each source event row to stores in its geographic scope.

    National events map to every store; regional events match ``locale_name``
    to store ``state``; local events match it to store ``city``.
    """
    event_columns = {
        "date",
        "type",
        "locale",
        "locale_name",
        "description",
        "transferred",
    }
    store_columns = {"store_nbr", "state", "city"}
    missing_events = sorted(event_columns - set(holidays_events.columns))
    missing_stores = sorted(store_columns - set(stores.columns))
    if missing_events or missing_stores:
        raise DataValidationError(
            "Holiday mapping requires "
            f"event columns {missing_events} and store columns {missing_stores}"
        )
    if not pd.api.types.is_datetime64_any_dtype(holidays_events["date"].dtype):
        raise DataValidationError("holidays_events.date must be parsed as datetime")
    if holidays_events[["date", "locale", "locale_name", "transferred"]].isna().any(
        axis=None
    ):
        raise DataValidationError(
            "Holiday date, locale, locale_name, and transferred values cannot be null"
        )
    if stores["store_nbr"].isna().any() or stores["store_nbr"].duplicated().any():
        raise DataValidationError("stores.store_nbr must be non-null and unique")

    supported_locales = {"National", "Regional", "Local"}
    unsupported = holidays_events.loc[
        ~holidays_events["locale"].isin(supported_locales), "locale"
    ]
    if not unsupported.empty:
        values = sorted({str(value) for value in unsupported})
        raise DataValidationError(f"Unsupported holiday locale values: {values}")

    location_columns = ["store_nbr", "state", "city"]
    locations = stores[location_columns].drop_duplicates()
    events = holidays_events.copy()
    events["_source_row_number"] = range(1, len(events) + 1)

    national = events.loc[events["locale"].eq("National")].copy()
    if not national.empty:
        national_map = national.merge(locations, how="cross")
    else:
        national_map = pd.DataFrame(
            columns=list(events.columns) + ["store_nbr", "state", "city"]
        )

    regional = events.loc[events["locale"].eq("Regional")].merge(
        locations,
        left_on="locale_name",
        right_on="state",
        how="left",
        indicator="_regional_match",
        validate="many_to_many",
    )
    local = events.loc[events["locale"].eq("Local")].merge(
        locations,
        left_on="locale_name",
        right_on="city",
        how="left",
        indicator="_local_match",
        validate="many_to_many",
    )
    unmatched_regional = regional["_regional_match"].eq("left_only")
    unmatched_local = local["_local_match"].eq("left_only")
    if unmatched_regional.any() or unmatched_local.any():
        details: list[str] = []
        if unmatched_regional.any():
            names = sorted(
                regional.loc[unmatched_regional, "locale_name"].astype(str).unique()
            )
            details.append(f"regional locale_name values with no state match: {names}")
        if unmatched_local.any():
            names = sorted(local.loc[unmatched_local, "locale_name"].astype(str).unique())
            details.append(f"local locale_name values with no city match: {names}")
        raise DataValidationError("Holiday mapping has unmatched locations: " + "; ".join(details))

    regional = regional.drop(columns="_regional_match")
    local = local.drop(columns="_local_match")
    mapped = pd.concat([national_map, regional, local], ignore_index=True)
    if mapped.empty:
        return pd.DataFrame(
            columns=list(events.columns) + ["store_nbr", "state", "city"]
        )

    missing_rows = set(events["_source_row_number"]) - set(
        mapped["_source_row_number"]
    )
    if missing_rows:
        raise DataValidationError(
            f"Holiday source rows have no store mapping: {sorted(missing_rows)}"
        )
    if mapped.duplicated(["_source_row_number", "store_nbr"]).any():
        raise DataValidationError("Holiday event-to-store mapping contains duplicates")
    return mapped


def build_holiday_store_mapping(
    holidays_events: pd.DataFrame,
    stores: pd.DataFrame,
) -> pd.DataFrame:
    """Build event-to-store associations with one-based source row numbers."""
    mapped = _map_holiday_rows_to_stores(holidays_events, stores)
    if mapped.empty:
        return pd.DataFrame(
            {
                "source_row_number": pd.Series(dtype="int64"),
                "store_nbr": pd.Series(dtype="int64"),
            }
        )
    return (
        mapped[["_source_row_number", "store_nbr"]]
        .rename(columns={"_source_row_number": "source_row_number"})
        .sort_values(["source_row_number", "store_nbr"], kind="stable")
        .reset_index(drop=True)
    )


def build_holiday_store_features(
    holidays_events: pd.DataFrame,
    stores: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate scoped holiday events to one row per date and store.

    Transferred status is retained as a separate count and boolean summary.
    """
    mapped = _map_holiday_rows_to_stores(holidays_events, stores)
    if mapped.empty:
        return pd.DataFrame(
            columns=[
                "date",
                "store_nbr",
                "holiday_event_count",
                "holiday_event_types",
                "holiday_transferred_event_count",
                "holiday_has_transferred_event",
                "holiday_descriptions",
            ]
        )
    features = (
        mapped.groupby(["date", "store_nbr"], as_index=False, sort=False)
        .agg(
            holiday_event_count=("_source_row_number", "size"),
            holiday_event_types=(
                "type",
                lambda values: tuple(sorted(set(values.dropna().astype(str)))),
            ),
            holiday_transferred_event_count=("transferred", "sum"),
            holiday_has_transferred_event=("transferred", "max"),
            holiday_descriptions=(
                "description",
                lambda values: tuple(sorted(set(values.dropna().astype(str)))),
            ),
        )
    )
    if features.duplicated(["date", "store_nbr"]).any():
        raise DataValidationError("Holiday features are not unique by date/store_nbr")
    return features


def _apply_oil_strategy(
    frame: pd.DataFrame,
    strategy: OilMissingStrategy,
) -> pd.DataFrame:
    """Preserve missing oil values while exposing date and price availability."""
    if strategy is not OilMissingStrategy.KEEP_MISSING_WITH_FLAG:
        raise DataValidationError(f"Unsupported oil missing-value strategy: {strategy!r}")

    prepared = frame.copy()
    date_available = prepared[JOIN_STATUS_COLUMN].eq("both")
    price_available = date_available & prepared["dcoilwtico_lag_1d"].notna()
    prepared["oil_date_available"] = date_available
    prepared["oil_price_available"] = price_available
    prepared["oil_price_missing"] = ~price_available
    return prepared.drop(columns=JOIN_STATUS_COLUMN)


def _lag_oil_features(
    oil: pd.DataFrame,
    forecast_origin: pd.Timestamp,
) -> pd.DataFrame:
    """Make prior-day prices available only when observed by the forecast origin."""
    lagged = oil.rename(
        columns={
            "date": "oil_observation_date",
            "dcoilwtico": "dcoilwtico_lag_1d",
        }
    ).copy()
    lagged["date"] = lagged["oil_observation_date"] + pd.Timedelta(days=1)
    return lagged.loc[
        lagged["oil_observation_date"].le(forecast_origin),
        ["date", "oil_observation_date", "dcoilwtico_lag_1d"],
    ]


def prepare_forecasting_data(
    datasets: Mapping[str, pd.DataFrame],
    *,
    oil_strategy: OilMissingStrategy,
) -> PreparedData:
    """Validate source tables and produce row-preserving, leakage-conscious data.

    Transactions stay separate because future transaction values are not
    available at the time forecasts are produced. Raw/source frames are only
    read; every join creates a new prepared dataframe.
    """
    quality_summary = validate_datasets(datasets)
    initial_train_rows = len(datasets["train"])
    initial_test_rows = len(datasets["test"])
    audits: list[JoinAudit] = []
    forecast_origin = datasets["train"]["date"].max()
    oil = _lag_oil_features(
        datasets["oil"][["date", "dcoilwtico"]],
        forecast_origin=forecast_origin,
    )
    stores = datasets["stores"][["store_nbr", "city", "state", "type", "cluster"]]
    holiday_features = build_holiday_store_features(
        datasets["holidays_events"], datasets["stores"]
    )

    prepared_tables: dict[str, pd.DataFrame] = {}
    for dataset_name in ("train", "test"):
        frame = datasets[dataset_name].copy()
        frame, store_audit = left_join_many_to_one(
            frame,
            stores,
            ["store_nbr"],
            join_name=f"{dataset_name}_to_stores",
        )
        audits.append(store_audit)
        if store_audit.unmatched_left_rows:
            raise DataValidationError(
                f"{dataset_name}: {store_audit.unmatched_left_rows} rows did not match stores"
            )
        frame = frame.drop(columns=JOIN_STATUS_COLUMN)

        frame, holiday_audit = left_join_many_to_one(
            frame,
            holiday_features,
            ["date", "store_nbr"],
            join_name=f"{dataset_name}_to_holiday_features",
        )
        audits.append(holiday_audit)
        frame["holiday_event_available"] = frame[JOIN_STATUS_COLUMN].eq("both")
        frame = frame.drop(columns=JOIN_STATUS_COLUMN)

        frame, oil_audit = left_join_many_to_one(
            frame,
            oil,
            ["date"],
            join_name=f"{dataset_name}_to_oil",
        )
        audits.append(oil_audit)
        frame = _apply_oil_strategy(frame, oil_strategy)

        expected_rows = initial_train_rows if dataset_name == "train" else initial_test_rows
        if len(frame) != expected_rows:
            raise DataValidationError(
                f"{dataset_name}: preprocessing changed row count "
                f"from {expected_rows} to {len(frame)}"
            )
        prepared_tables[dataset_name] = frame

    return PreparedData(
        train=prepared_tables["train"],
        test=prepared_tables["test"],
        transactions=datasets["transactions"].copy(),
        holiday_features=holiday_features,
        quality_summary=quality_summary,
        join_audit=pd.DataFrame([audit.as_record() for audit in audits]),
        sales_review_flags=sales_outlier_review_flags(datasets["train"]),
    )


def load_and_prepare(
    data_dir: str | Path,
    *,
    oil_strategy: OilMissingStrategy,
) -> PreparedData:
    """Load the six raw CSVs and apply the explicitly selected safe pipeline."""
    datasets = load_raw_datasets(data_dir)
    return prepare_forecasting_data(datasets, oil_strategy=oil_strategy)