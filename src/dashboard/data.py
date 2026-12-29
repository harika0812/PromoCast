"""Read-only, business-grain sales tables for the PromoCast Streamlit app."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data.ingestion import DataValidationError


def build_dashboard_tables(
    train: pd.DataFrame,
    holiday_features: pd.DataFrame,
    *,
    history_days: int = 90,
) -> dict[str, Any]:
    """Aggregate prepared source data without changing or dropping observations."""
    required_train = {
        "date",
        "store_nbr",
        "family",
        "sales",
        "onpromotion",
        "city",
        "state",
        "type",
        "cluster",
    }
    missing_train = sorted(required_train - set(train.columns))
    if missing_train:
        raise DataValidationError(
            f"Dashboard sales data is missing columns: {missing_train}"
        )
    required_holidays = {
        "date",
        "store_nbr",
        "holiday_event_count",
        "holiday_transferred_event_count",
    }
    missing_holidays = sorted(required_holidays - set(holiday_features.columns))
    if missing_holidays:
        raise DataValidationError(
            f"Dashboard holiday data is missing columns: {missing_holidays}"
        )
    if not pd.api.types.is_datetime64_any_dtype(train["date"].dtype):
        raise DataValidationError("Dashboard sales dates must be parsed datetimes.")
    if train[["date", "store_nbr", "family", "sales"]].isna().any(axis=None):
        raise DataValidationError("Dashboard sales keys and values cannot be null.")
    if train.duplicated(["date", "store_nbr", "family"]).any():
        raise DataValidationError("Dashboard sales data has duplicate series/date rows.")
    if train["sales"].lt(0).any():
        raise DataValidationError("Dashboard sales must be nonnegative.")
    if not isinstance(history_days, int) or isinstance(history_days, bool) or history_days < 1:
        raise ValueError("history_days must be a positive integer.")

    daily_sales = (
        train.groupby("date", as_index=False, sort=True)
        .agg(
            total_sales=("sales", "sum"),
            sales_observations=("sales", "size"),
            active_stores=("store_nbr", "nunique"),
            product_families=("family", "nunique"),
        )
    )
    daily_sales["average_sales_per_observation"] = (
        daily_sales["total_sales"] / daily_sales["sales_observations"]
    )

    store_daily = (
        train.groupby(
            ["date", "store_nbr", "city", "state", "type", "cluster"],
            as_index=False,
            sort=True,
        )
        .agg(
            daily_sales=("sales", "sum"),
            sales_observations=("sales", "size"),
        )
        .rename(columns={"type": "store_type"})
    )

    family_daily = (
        train.groupby(["date", "family"], as_index=False, sort=True)
        .agg(
            family_sales=("sales", "sum"),
            sales_observations=("sales", "size"),
        )
    )

    promotion_rows = train.loc[
        :, ["date", "family", "sales", "onpromotion"]
    ].copy()
    promotion_rows["promotion_status"] = np.select(
        [
            promotion_rows["onpromotion"].isna(),
            promotion_rows["onpromotion"].gt(0),
        ],
        ["unknown", "promoted"],
        default="not_promoted",
    )
    promotion_daily = (
        promotion_rows.groupby(
            ["date", "family", "promotion_status"],
            as_index=False,
            sort=True,
        )
        .agg(
            total_sales=("sales", "sum"),
            sales_observations=("sales", "size"),
            average_promotion_count=("onpromotion", "mean"),
        )
    )
    promotion_daily["average_sales_per_observation"] = (
        promotion_daily["total_sales"] / promotion_daily["sales_observations"]
    )

    store_date_sales = store_daily.loc[:, ["date", "store_nbr", "daily_sales"]]
    holiday_daily = store_date_sales.merge(
        holiday_features.loc[
            :,
            [
                "date",
                "store_nbr",
                "holiday_event_count",
                "holiday_transferred_event_count",
            ],
        ],
        on=["date", "store_nbr"],
        how="left",
        validate="one_to_one",
    )
    holiday_daily["mapped_event_count"] = (
        holiday_daily["holiday_event_count"].fillna(0).astype("int64")
    )
    holiday_daily["transferred_event_count"] = (
        holiday_daily["holiday_transferred_event_count"].fillna(0).astype("int64")
    )
    holiday_daily["non_transferred_event_count"] = (
        holiday_daily["mapped_event_count"] - holiday_daily["transferred_event_count"]
    )
    holiday_daily["mapped_event_status"] = np.select(
        [
            holiday_daily["non_transferred_event_count"].gt(0)
            & holiday_daily["transferred_event_count"].gt(0),
            holiday_daily["non_transferred_event_count"].gt(0),
            holiday_daily["transferred_event_count"].gt(0),
        ],
        ["both statuses", "non-transferred only", "transferred only"],
        default="no mapped event",
    )
    holiday_daily = holiday_daily.loc[
        :,
        [
            "date",
            "store_nbr",
            "daily_sales",
            "mapped_event_count",
            "transferred_event_count",
            "non_transferred_event_count",
            "mapped_event_status",
        ],
    ]

    final_date = train["date"].max()
    history_start = final_date - pd.Timedelta(days=history_days - 1)
    planning_history = (
        train.loc[
            train["date"].ge(history_start),
            ["date", "store_nbr", "family", "sales"],
        ]
        .rename(columns={"sales": "actual_sales"})
        .sort_values(["date", "store_nbr", "family"], kind="stable")
        .reset_index(drop=True)
    )

    return {
        "daily_sales": daily_sales,
        "store_daily": store_daily,
        "family_daily": family_daily,
        "promotion_daily": promotion_daily,
        "holiday_daily": holiday_daily,
        "planning_history": planning_history,
        "summary": {
            "training_start": train["date"].min().date().isoformat(),
            "training_end": final_date.date().isoformat(),
            "training_rows": int(len(train)),
            "observed_days": int(train["date"].nunique()),
            "store_count": int(train["store_nbr"].nunique()),
            "family_count": int(train["family"].nunique()),
            "zero_sales_rows": int(train["sales"].eq(0).sum()),
            "total_sales": float(train["sales"].sum()),
        },
    }
