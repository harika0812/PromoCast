"""Tests for business-grain dashboard summaries."""

from __future__ import annotations

import pandas as pd
import pytest

from src.dashboard.data import build_dashboard_tables
from src.data import DataValidationError


@pytest.fixture
def dashboard_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2020-01-01", "2020-01-01", "2020-01-01", "2020-01-02"]
            ),
            "store_nbr": [1, 1, 2, 1],
            "family": ["A", "B", "A", "A"],
            "sales": [10.0, 5.0, 2.0, 7.0],
            "onpromotion": [0.0, 0.0, float("nan"), 1.0],
            "city": ["Quito", "Quito", "Cuenca", "Quito"],
            "state": ["Pichincha", "Pichincha", "Azuay", "Pichincha"],
            "type": ["A", "A", "B", "A"],
            "cluster": [1, 1, 2, 1],
        }
    )
    holiday_features = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01", "2020-01-02"]),
            "store_nbr": [1, 1],
            "holiday_event_count": [2, 1],
            "holiday_transferred_event_count": [1, 1],
        }
    )
    return train, holiday_features


def test_summaries_reconcile_to_all_source_sales_and_keep_inputs_unchanged(
    dashboard_inputs: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    train, holidays = dashboard_inputs
    original_train = train.copy(deep=True)
    original_holidays = holidays.copy(deep=True)

    tables = build_dashboard_tables(train, holidays)

    assert tables["summary"]["training_rows"] == len(train)
    assert tables["summary"]["total_sales"] == pytest.approx(train["sales"].sum())
    assert tables["daily_sales"]["total_sales"].sum() == pytest.approx(24.0)
    assert tables["store_daily"]["daily_sales"].sum() == pytest.approx(24.0)
    assert tables["family_daily"]["family_sales"].sum() == pytest.approx(24.0)
    assert train.equals(original_train)
    assert holidays.equals(original_holidays)


def test_promotion_average_uses_observation_counts_and_holiday_status_is_mapped(
    dashboard_inputs: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    train, holidays = dashboard_inputs

    tables = build_dashboard_tables(train, holidays)

    promotion = tables["promotion_daily"].groupby("promotion_status").agg(
        sales=("total_sales", "sum"),
        rows=("sales_observations", "sum"),
    )
    assert promotion.loc["promoted", "sales"] / promotion.loc["promoted", "rows"] == 7.0
    assert (
        promotion.loc["not_promoted", "sales"] / promotion.loc["not_promoted", "rows"]
        == 7.5
    )
    assert promotion.loc["unknown", "sales"] / promotion.loc["unknown", "rows"] == 2.0

    statuses = tables["holiday_daily"].set_index(["date", "store_nbr"])[
        "mapped_event_status"
    ]
    assert statuses.loc[pd.Timestamp("2020-01-01"), 1] == "both statuses"
    assert statuses.loc[pd.Timestamp("2020-01-01"), 2] == "no mapped event"
    assert statuses.loc[pd.Timestamp("2020-01-02"), 1] == "transferred only"


def test_history_window_and_duplicate_guard(
    dashboard_inputs: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    train, holidays = dashboard_inputs
    tables = build_dashboard_tables(train, holidays, history_days=1)
    assert tables["planning_history"]["date"].unique().tolist() == [
        pd.Timestamp("2020-01-02")
    ]

    duplicate = pd.concat([train, train.iloc[[0]]], ignore_index=True)
    with pytest.raises(DataValidationError, match="duplicate"):
        build_dashboard_tables(duplicate, holidays)
