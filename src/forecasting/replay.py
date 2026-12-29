"""Historical replay evaluation for the Store Sales dataset."""

from __future__ import annotations

from datetime import date

import pandas as pd

from src.data.ingestion import DataValidationError
from src.forecasting.models import BacktestResult, ForecastConfig, run_model_backtest


def summarize_origin_metrics(origin_metrics: pd.DataFrame) -> pd.DataFrame:
    """Summarize model performance and wins against seasonal naive per origin."""
    required = {"origin_date", "model", "mae", "rmse", "rmsle"}
    missing = sorted(required - set(origin_metrics.columns))
    if missing:
        raise ValueError(f"Origin metrics are missing columns: {missing}")
    if origin_metrics.duplicated(["origin_date", "model"]).any():
        raise ValueError("Origin metrics contain duplicate origin/model rows.")
    if set(origin_metrics["model"]) != {
        "lightgbm",
        "holt_winters",
        "seasonal_naive",
    }:
        raise ValueError("Every origin must have all three model results.")

    baseline = origin_metrics.loc[
        origin_metrics["model"].eq("seasonal_naive"),
        ["origin_date", "rmsle"],
    ].rename(columns={"rmsle": "baseline_rmsle"})
    compared = origin_metrics.merge(
        baseline,
        on="origin_date",
        how="left",
        validate="many_to_one",
    )
    if compared["baseline_rmsle"].isna().any():
        raise ValueError("Every origin must include a seasonal-naive baseline.")
    compared["beats_seasonal_naive"] = compared["rmsle"].lt(
        compared["baseline_rmsle"]
    )
    best_models = (
        compared.loc[
            compared["rmsle"].eq(
                compared.groupby("origin_date")["rmsle"].transform("min")
            )
        ]
        .groupby("model")["origin_date"]
        .nunique()
    )
    summary = (
        compared.groupby("model", as_index=False)
        .agg(
            origins=("origin_date", "nunique"),
            mean_mae=("mae", "mean"),
            median_mae=("mae", "median"),
            mean_rmse=("rmse", "mean"),
            median_rmse=("rmse", "median"),
            mean_rmsle=("rmsle", "mean"),
            median_rmsle=("rmsle", "median"),
            origins_better_than_seasonal_naive=("beats_seasonal_naive", "sum"),
        )
    )
    summary["best_rmsle_origins"] = (
        summary["model"].map(best_models).fillna(0).astype("int64")
    )
    return summary.sort_values(
        ["mean_rmsle", "model"],
        kind="stable",
    ).reset_index(drop=True)


def run_historical_replay(
    training_data: pd.DataFrame,
    *,
    origin_date: str | date | pd.Timestamp,
    config: ForecastConfig = ForecastConfig(),
) -> BacktestResult:
    """Forecast after a historical cutoff and score against later observed sales.

    Only source rows through the requested forecast horizon are passed into the
    existing backtest. The forecaster uses later rows for known covariates and
    final scoring, while its recursive prediction path never reads their sales.
    """
    try:
        origin = pd.Timestamp(origin_date).normalize()
    except (TypeError, ValueError) as error:
        raise ValueError("origin_date must be a valid calendar date.") from error
    if pd.isna(origin):
        raise ValueError("origin_date must be a valid calendar date.")
    if config.horizon_days < 1:
        raise ValueError("horizon_days must be a positive integer.")
    if not pd.api.types.is_datetime64_any_dtype(training_data["date"].dtype):
        raise DataValidationError("Historical replay dates must be parsed datetimes.")

    available_dates = pd.DatetimeIndex(
        training_data["date"].drop_duplicates().sort_values()
    )
    if origin not in available_dates:
        raise DataValidationError(
            f"Historical origin {origin.date()} is not present in the training data."
        )

    validation_dates = pd.date_range(
        origin + pd.Timedelta(days=1),
        periods=config.horizon_days,
        freq="D",
    )
    observed_after_origin = available_dates[available_dates > origin][
        : config.horizon_days
    ]
    if not observed_after_origin.equals(validation_dates):
        raise DataValidationError(
            "The training data does not contain every day in the requested "
            "historical replay horizon."
        )

    replay_data = training_data.loc[
        training_data["date"].le(validation_dates[-1])
    ].copy()
    result = run_model_backtest(replay_data, config=config)
    if (
        result.training_end != origin
        or result.validation_start != validation_dates[0]
        or result.validation_end != validation_dates[-1]
    ):
        raise DataValidationError(
            "Historical replay did not use the requested origin and forecast horizon."
        )
    return result
