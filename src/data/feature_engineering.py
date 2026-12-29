"""Leakage-conscious feature engineering for daily store/family sales."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .ingestion import DataValidationError


SERIES_KEYS = ("store_nbr", "family")
REQUIRED_FEATURE_COLUMNS = (
    "date",
    "store_nbr",
    "family",
    "sales",
    "onpromotion",
    "city",
    "state",
    "type",
    "cluster",
    "holiday_event_available",
    "holiday_event_count",
    "holiday_transferred_event_count",
)
SALES_LAGS = (1, 7, 14, 30)
ROLLING_WINDOWS = (7, 14, 30)


@dataclass(frozen=True)
class ChronologicalSplit:
    """Date-disjoint train and validation frames for walk-forward evaluation."""

    train: pd.DataFrame
    validation: pd.DataFrame
    validation_start: pd.Timestamp


def build_sales_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add calendar, prior-sales, promotion, holiday, and entity features.

    The input must contain at most one observed row per date/store/family.
    Calendar gaps are preserved: a lag is missing when that exact prior date
    has no row, and a rolling mean is missing unless every day in its prior
    calendar window has an observed sales value. No sales values are imputed.
    """
    missing_columns = sorted(set(REQUIRED_FEATURE_COLUMNS) - set(frame.columns))
    if missing_columns:
        raise DataValidationError(
            f"Feature engineering is missing required columns: {missing_columns}"
        )

    features = frame.copy().reset_index(drop=True)
    if not pd.api.types.is_datetime64_any_dtype(features["date"].dtype):
        raise DataValidationError("Feature engineering requires parsed datetime dates.")
    if not pd.api.types.is_numeric_dtype(features["sales"].dtype):
        raise DataValidationError("Feature engineering requires numeric sales targets.")
    if features[["date", *SERIES_KEYS]].isna().any(axis=None):
        raise DataValidationError("Feature engineering keys cannot contain null values.")
    if features["sales"].isna().any():
        raise DataValidationError("Feature engineering requires observed sales targets.")
    if features.duplicated(["date", *SERIES_KEYS]).any():
        raise DataValidationError(
            "Feature engineering requires unique date/store_nbr/family rows."
        )

    features["_input_order"] = range(len(features))
    features = features.sort_values(
        [*SERIES_KEYS, "date"], kind="stable"
    ).reset_index(drop=True)

    dates = features["date"]
    features["day"] = dates.dt.day.astype("int8")
    features["day_of_week"] = dates.dt.day_of_week.astype("int8")
    features["week"] = dates.dt.isocalendar().week.astype("int16")
    features["month"] = dates.dt.month.astype("int8")
    features["year"] = dates.dt.year.astype("int16")
    features["is_weekend"] = dates.dt.day_of_week.ge(5)

    sales_by_date = features.set_index([*SERIES_KEYS, "date"])["sales"]
    for lag in SALES_LAGS:
        prior_dates = pd.MultiIndex.from_arrays(
            [
                features["store_nbr"].to_numpy(),
                features["family"].to_numpy(),
                (features["date"] - pd.Timedelta(days=lag)).to_numpy(),
            ],
            names=[*SERIES_KEYS, "date"],
        )
        features[f"sales_lag_{lag}d"] = sales_by_date.reindex(prior_dates).to_numpy()
    for window in ROLLING_WINDOWS:
        rolling_mean = (
            features.groupby(list(SERIES_KEYS), sort=False)
            .rolling(
                window=f"{window}D",
                on="date",
                closed="left",
                min_periods=window,
            )["sales"]
            .mean()
        )
        features[f"sales_rolling_mean_{window}d"] = rolling_mean.to_numpy()

    promotion_known = features["onpromotion"].notna()
    features["is_on_promotion"] = (
        features["onpromotion"]
        .gt(0)
        .where(promotion_known)
        .astype("boolean")
    )

    event_available = features["holiday_event_available"].fillna(False).astype(bool)
    features["has_holiday_event"] = event_available
    features["holiday_event_count_feature"] = (
        features["holiday_event_count"].where(event_available, 0)
    )
    features["holiday_transferred_event_count_feature"] = (
        features["holiday_transferred_event_count"].where(event_available, 0)
    )

    return (
        features.sort_values("_input_order", kind="stable")
        .drop(columns="_input_order")
        .reset_index(drop=True)
    )


def chronological_train_validation_split(
    features: pd.DataFrame,
    *,
    validation_days: int,
) -> ChronologicalSplit:
    """Split features by date, reserving the last N unique dates for validation.

    This split is intended for rolling-origin one-day-ahead evaluation. All
    target-derived columns must have been created with ``build_sales_features``;
    their shift ensures a prediction date can use only preceding observed sales.
    For a fixed-origin multi-day forecast, later-horizon lags require recursive
    predictions instead of actual validation targets.
    """
    if (
        not isinstance(validation_days, int)
        or isinstance(validation_days, bool)
        or validation_days <= 0
    ):
        raise ValueError("validation_days must be a positive integer.")
    if "date" not in features.columns:
        raise DataValidationError("Chronological splitting requires a date column.")
    if not pd.api.types.is_datetime64_any_dtype(features["date"].dtype):
        raise DataValidationError("Chronological splitting requires datetime dates.")

    unique_dates = pd.Index(features["date"].dropna().unique()).sort_values()
    if features["date"].isna().any():
        raise DataValidationError("Chronological splitting does not allow null dates.")
    if validation_days >= len(unique_dates):
        raise ValueError(
            "validation_days must be smaller than the number of unique dates."
        )

    validation_start = pd.Timestamp(unique_dates[-validation_days])
    train = features.loc[features["date"].lt(validation_start)].copy()
    validation = features.loc[features["date"].ge(validation_start)].copy()
    if train.empty or validation.empty:
        raise DataValidationError("Chronological split produced an empty partition.")
    if train["date"].max() >= validation["date"].min():
        raise DataValidationError("Train and validation dates overlap.")

    return ChronologicalSplit(
        train=train.reset_index(drop=True),
        validation=validation.reset_index(drop=True),
        validation_start=validation_start,
    )
