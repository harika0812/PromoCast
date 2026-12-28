"""Focused tests for the reusable, non-destructive data pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data import (
    DataValidationError,
    DATE_COLUMNS,
    OilMissingStrategy,
    build_holiday_store_features,
    build_holiday_store_mapping,
    left_join_many_to_one,
    load_raw_datasets,
    prepare_forecasting_data,
    validate_composite_key_uniqueness,
    validate_datasets,
    validate_store_references,
)
from src.data.postgres_ingestion import _validate_database_constraints


def _sample_datasets() -> dict[str, pd.DataFrame]:
    dates = pd.to_datetime(
        [
            "2017-01-01",
            "2017-01-02",
            "2017-01-03",
            "2017-01-04",
            "2017-01-05",
        ]
    )
    train = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "date": [dates[0], dates[0], dates[1], dates[2]],
            "store_nbr": [1, 2, 1, 1],
            "family": ["Grocery I"] * 4,
            "sales": [0.0, 10.0, 1000.0, 5.0],
            "onpromotion": [0, 1, 0, 0],
        }
    )
    test = pd.DataFrame(
        {
            "id": [5, 6],
            "date": [dates[3], dates[4]],
            "store_nbr": [1, 2],
            "family": ["Grocery I", "Grocery I"],
            "onpromotion": [0, 0],
        }
    )
    stores = pd.DataFrame(
        {
            "store_nbr": [1, 2],
            "city": ["Alpha", "Beta"],
            "state": ["A", "B"],
            "type": ["D", "E"],
            "cluster": [1, 2],
        }
    )
    oil = pd.DataFrame(
        {
            "date": [dates[0], dates[1], dates[2], dates[3]],
            "dcoilwtico": [1.0, float("nan"), 1.5, 2.0],
        }
    )
    holidays_events = pd.DataFrame(
        {
            "date": [dates[0], dates[1], dates[1]],
            "type": ["Holiday", "Event", "Holiday"],
            "locale": ["National", "Regional", "Local"],
            "locale_name": ["Ecuador", "A", "Alpha"],
            "description": ["National day", "State event", "City holiday"],
            "transferred": [False, True, False],
        }
    )
    transactions = pd.DataFrame(
        {
            "date": [dates[0], dates[1]],
            "store_nbr": [1, 1],
            "transactions": [5, 2],
        }
    )
    return {
        "train": train,
        "test": test,
        "stores": stores,
        "oil": oil,
        "holidays_events": holidays_events,
        "transactions": transactions,
    }


def test_ingestion_loads_all_csvs_and_does_not_change_source_files(
    tmp_path: Path,
) -> None:
    datasets = _sample_datasets()
    for dataset_name, frame in datasets.items():
        frame.to_csv(tmp_path / f"{dataset_name}.csv", index=False)
    original_bytes = {
        path.name: path.read_bytes() for path in tmp_path.glob("*.csv")
    }

    loaded = load_raw_datasets(tmp_path)

    assert set(loaded) == set(datasets)
    assert all(
        pd.api.types.is_datetime64_any_dtype(loaded[dataset_name][column])
        for dataset_name, columns in DATE_COLUMNS.items()
        for column in columns
    )
    assert {path.name: path.read_bytes() for path in tmp_path.glob("*.csv")} == original_bytes


def test_ingestion_rejects_missing_required_columns(tmp_path: Path) -> None:
    datasets = _sample_datasets()
    datasets["train"] = datasets["train"].drop(columns="sales")
    for dataset_name, frame in datasets.items():
        frame.to_csv(tmp_path / f"{dataset_name}.csv", index=False)

    with pytest.raises(DataValidationError, match="train is missing required columns"):
        load_raw_datasets(tmp_path)


def test_business_keys_and_store_references_are_validated() -> None:
    datasets = _sample_datasets()
    validate_composite_key_uniqueness(datasets)
    validate_store_references(datasets)

    datasets["train"] = pd.concat(
        [datasets["train"], datasets["train"].iloc[[0]]], ignore_index=True
    )
    with pytest.raises(DataValidationError, match="Key uniqueness"):
        validate_composite_key_uniqueness(datasets)

    datasets = _sample_datasets()
    datasets["test"].loc[0, "store_nbr"] = 99
    with pytest.raises(DataValidationError, match="Unknown store_nbr"):
        validate_store_references(datasets)


def test_postgres_contract_rejects_cross_split_duplicate_ids_and_negative_sales() -> None:
    datasets = _sample_datasets()
    datasets["test"].loc[0, "id"] = datasets["train"].loc[0, "id"]
    with pytest.raises(DataValidationError, match="unique across train and test"):
        _validate_database_constraints(datasets)

    datasets = _sample_datasets()
    datasets["train"].loc[0, "sales"] = -1
    with pytest.raises(DataValidationError, match="sales targets must be nonnegative"):
        _validate_database_constraints(datasets)


def test_schema_types_and_quality_summary_are_checked() -> None:
    datasets = _sample_datasets()

    summary = validate_datasets(datasets)

    oil_missing = summary.loc[
        summary["dataset"].eq("oil") & summary["check"].eq("missing_values")
    ].iloc[0]
    assert oil_missing["affected_records"] == 1
    assert oil_missing["percentage"] > 0

    datasets["train"] = datasets["train"].drop(columns="sales")
    with pytest.raises(DataValidationError, match="missing columns"):
        validate_datasets(datasets)


def test_holiday_events_are_scoped_before_aggregation() -> None:
    datasets = _sample_datasets()

    features = build_holiday_store_features(
        datasets["holidays_events"], datasets["stores"]
    )

    assert not features.duplicated(["date", "store_nbr"]).any()
    national_day = features.loc[features["date"].eq(pd.Timestamp("2017-01-01"))]
    assert set(national_day["store_nbr"]) == {1, 2}
    state_and_city_events = features.loc[
        features["date"].eq(pd.Timestamp("2017-01-02"))
        & features["store_nbr"].eq(1)
    ].iloc[0]
    assert state_and_city_events["holiday_event_count"] == 2
    assert state_and_city_events["holiday_transferred_event_count"] == 1
    assert state_and_city_events["holiday_has_transferred_event"]


def test_holiday_mapping_preserves_one_based_source_row_numbers() -> None:
    datasets = _sample_datasets()

    mapping = build_holiday_store_mapping(
        datasets["holidays_events"], datasets["stores"]
    )

    assert set(map(tuple, mapping.to_numpy())) == {
        (1, 1),
        (1, 2),
        (2, 1),
        (3, 1),
    }


def test_many_to_one_join_rejects_right_side_duplicate_keys() -> None:
    left = pd.DataFrame({"date": pd.to_datetime(["2017-01-01", "2017-01-02"])})
    right = pd.DataFrame(
        {
            "date": pd.to_datetime(["2017-01-01", "2017-01-01"]),
            "value": [1, 2],
        }
    )

    with pytest.raises(DataValidationError, match="duplicate key rows"):
        left_join_many_to_one(left, right, ["date"], join_name="test_join")


def test_preparation_preserves_rows_missingness_transactions_and_sales() -> None:
    datasets = _sample_datasets()
    original_train = datasets["train"].copy(deep=True)
    original_test = datasets["test"].copy(deep=True)
    original_oil = datasets["oil"].copy(deep=True)
    original_transactions = datasets["transactions"].copy(deep=True)

    prepared = prepare_forecasting_data(
        datasets,
        oil_strategy=OilMissingStrategy.KEEP_MISSING_WITH_FLAG,
    )

    assert len(prepared.train) == len(original_train)
    assert len(prepared.test) == len(original_test)
    assert prepared.train["sales"].tolist() == original_train["sales"].tolist()
    assert prepared.train["sales"].max() == 1000.0
    assert prepared.sales_review_flags.sum() == 1
    assert prepared.transactions.equals(original_transactions)
    assert prepared.join_audit["row_delta"].eq(0).all()

    jan_3 = prepared.train.loc[prepared.train["date"].eq(pd.Timestamp("2017-01-03"))].iloc[0]
    assert pd.isna(jan_3["dcoilwtico_lag_1d"])
    assert jan_3["oil_observation_date"] == pd.Timestamp("2017-01-02")
    assert jan_3["oil_date_available"]
    assert not jan_3["oil_price_available"]
    first_test_row = prepared.test.iloc[0]
    assert first_test_row["dcoilwtico_lag_1d"] == 1.5
    assert first_test_row["oil_observation_date"] == pd.Timestamp("2017-01-03")
    assert first_test_row["oil_price_available"]
    future_oil_row = prepared.test.iloc[1]
    assert pd.isna(future_oil_row["dcoilwtico_lag_1d"])
    assert not future_oil_row["oil_date_available"]
    assert future_oil_row["oil_price_missing"]

    pd.testing.assert_frame_equal(datasets["train"], original_train)
    pd.testing.assert_frame_equal(datasets["test"], original_test)
    pd.testing.assert_frame_equal(datasets["oil"], original_oil)
    pd.testing.assert_frame_equal(datasets["transactions"], original_transactions)
