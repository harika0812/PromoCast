"""Tests for leakage-conscious sales features and chronological splitting."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data import (
    DataValidationError,
    build_sales_features,
    chronological_train_validation_split,
)


def _feature_input(days: int = 40) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=days, freq="D")
    frame = pd.DataFrame(
        {
            "date": dates,
            "store_nbr": 1,
            "family": "GROCERY I",
            "sales": range(1, days + 1),
            "onpromotion": [0] * days,
            "city": "Quito",
            "state": "Pichincha",
            "type": "A",
            "cluster": 1,
            "holiday_event_available": [False] * days,
            "holiday_event_count": [float("nan")] * days,
            "holiday_transferred_event_count": [float("nan")] * days,
        }
    )
    if days > 10:
        frame.loc[10, "onpromotion"] = 2
        frame.loc[10, "holiday_event_available"] = True
        frame.loc[10, "holiday_event_count"] = 1
        frame.loc[10, "holiday_transferred_event_count"] = 0
    return frame


def test_sales_features_are_prior_only_and_preserve_input() -> None:
    source = _feature_input()
    original = source.copy(deep=True)

    features = build_sales_features(source)

    pd.testing.assert_frame_equal(source, original)
    assert pd.isna(features.loc[0, "sales_lag_1d"])
    assert features.loc[1, "sales_lag_1d"] == source.loc[0, "sales"]
    assert features.loc[7, "sales_lag_7d"] == source.loc[0, "sales"]
    assert features.loc[7, "sales_rolling_mean_7d"] == pytest.approx(4.0)
    assert features.loc[13, "sales_rolling_mean_7d"] == pytest.approx(10.0)
    assert pd.isna(features.loc[13, "sales_rolling_mean_14d"])
    assert features.loc[30, "sales_rolling_mean_30d"] == pytest.approx(15.5)
    assert features.loc[10, "day"] == 11
    assert features.loc[10, "week"] == 2
    assert features.loc[10, "month"] == 1
    assert features.loc[10, "year"] == 2020
    assert features.loc[10, "is_on_promotion"]
    assert features.loc[10, "has_holiday_event"]
    assert features.loc[10, "holiday_event_count_feature"] == 1
    assert features.loc[0, "holiday_event_count_feature"] == 0
    assert features.loc[10, "store_nbr"] == 1
    assert features.loc[10, "family"] == "GROCERY I"
    assert features.loc[10, "cluster"] == 1

    changed_targets = source.copy()
    changed_targets.loc[10, "sales"] = 50000
    changed_targets.loc[11, "sales"] = 90000
    changed_features = build_sales_features(changed_targets)
    assert changed_features.loc[10, "sales_lag_1d"] == features.loc[10, "sales_lag_1d"]
    assert (
        changed_features.loc[10, "sales_rolling_mean_7d"]
        == features.loc[10, "sales_rolling_mean_7d"]
    )


def test_feature_builder_preserves_calendar_gaps_without_imputation() -> None:
    frame = _feature_input().drop(index=4).reset_index(drop=True)

    features = build_sales_features(frame)

    assert len(features) == len(frame)
    jan_6 = features.loc[features["date"].eq(pd.Timestamp("2020-01-06"))].iloc[0]
    assert pd.isna(jan_6["sales_lag_1d"])
    jan_8 = features.loc[features["date"].eq(pd.Timestamp("2020-01-08"))].iloc[0]
    assert pd.isna(jan_8["sales_rolling_mean_7d"])


def test_feature_builder_rejects_duplicate_series_dates() -> None:
    frame = pd.concat(
        [_feature_input(days=3), _feature_input(days=3).iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(DataValidationError, match="unique date/store_nbr/family"):
        build_sales_features(frame)


def test_chronological_split_reserves_last_dates_without_overlap() -> None:
    features = build_sales_features(_feature_input(days=40))

    split = chronological_train_validation_split(features, validation_days=5)

    assert split.validation_start == pd.Timestamp("2020-02-05")
    assert split.train["date"].max() < split.validation["date"].min()
    assert split.validation["date"].nunique() == 5
    assert split.validation.iloc[0]["sales_lag_1d"] == split.train.iloc[-1]["sales"]
    assert split.validation.iloc[1]["sales_lag_1d"] == split.validation.iloc[0]["sales"]


@pytest.mark.parametrize("validation_days", [0, -1, 1.5, 40])
def test_chronological_split_rejects_invalid_validation_window(
    validation_days: int | float,
) -> None:
    features = build_sales_features(_feature_input(days=40))

    with pytest.raises(ValueError):
        chronological_train_validation_split(
            features,
            validation_days=validation_days,
        )
