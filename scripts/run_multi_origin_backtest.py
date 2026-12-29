"""Compare all three forecasting models across seasonal historical origins."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import OilMissingStrategy, load_and_prepare  # noqa: E402
from src.forecasting import (  # noqa: E402
    ForecastConfig,
    run_historical_replay,
    summarize_origin_metrics,
)

DEFAULT_ORIGINS = (
    "2015-02-15",
    "2015-05-15",
    "2015-08-15",
    "2015-11-15",
    "2016-02-15",
    "2016-05-15",
    "2016-08-15",
    "2016-11-15",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw",
        help="Directory containing the six original CSV files.",
    )
    parser.add_argument(
        "--origin-dates",
        nargs="+",
        default=list(DEFAULT_ORIGINS),
        help="Space-separated forecast origins (YYYY-MM-DD), one per season.",
    )
    parser.add_argument("--horizon-days", type=int, default=16)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "forecasting" / "multi_origin",
        help="Root directory for multi-origin comparison artifacts.",
    )
    parser.add_argument("--lgbm-estimators", type=int, default=100)
    parser.add_argument("--lgbm-jobs", type=int, default=4)
    args = parser.parse_args()

    origins = [pd.Timestamp(value).normalize() for value in args.origin_dates]
    if len(set(origins)) != len(origins):
        parser.error("--origin-dates cannot contain duplicates.")
    config = ForecastConfig(
        horizon_days=args.horizon_days,
        lgbm_estimators=args.lgbm_estimators,
        lgbm_jobs=args.lgbm_jobs,
    )

    print("Loading and validating the historical CSV data.", flush=True)
    prepared = load_and_prepare(
        args.data_dir,
        oil_strategy=OilMissingStrategy.KEEP_MISSING_WITH_FLAG,
    )
    metric_parts: list[pd.DataFrame] = []
    prediction_parts: list[pd.DataFrame] = []
    for index, origin in enumerate(origins, start=1):
        print(
            f"[{index}/{len(origins)}] Forecasting {config.horizon_days} days "
            f"after {origin.date()}.",
            flush=True,
        )
        result = run_historical_replay(
            prepared.train,
            origin_date=origin,
            config=config,
        )
        metrics = result.metrics.copy()
        metrics.insert(0, "origin_date", origin.date().isoformat())
        metric_parts.append(metrics)
        predictions = result.predictions.copy()
        predictions.insert(0, "origin_date", origin.date().isoformat())
        prediction_parts.append(predictions)
        print(metrics.loc[:, ["model", "mae", "rmse", "rmsle"]].to_string(index=False))

    origin_metrics = pd.concat(metric_parts, ignore_index=True)
    predictions = pd.concat(prediction_parts, ignore_index=True)
    summary = summarize_origin_metrics(origin_metrics)
    baseline_comparison = origin_metrics.merge(
        origin_metrics.loc[
            origin_metrics["model"].eq("seasonal_naive"),
            ["origin_date", "rmsle"],
        ].rename(columns={"rmsle": "seasonal_naive_rmsle"}),
        on="origin_date",
        validate="many_to_one",
    )
    baseline_comparison["rmsle_difference_vs_baseline"] = (
        baseline_comparison["rmsle"]
        - baseline_comparison["seasonal_naive_rmsle"]
    )
    baseline_comparison["beats_seasonal_naive"] = (
        baseline_comparison["rmsle_difference_vs_baseline"].lt(0)
    )

    actual_totals = (
        predictions.drop_duplicates(["origin_date", "date", "store_nbr", "family"])
        .groupby("origin_date", as_index=False)["actual"]
        .sum()
        .rename(columns={"actual": "actual_total"})
    )
    forecast_totals = (
        predictions.groupby(["origin_date", "model"], as_index=False)["prediction"]
        .sum()
        .rename(columns={"prediction": "forecast_total"})
    )
    portfolio_totals = forecast_totals.merge(
        actual_totals,
        on="origin_date",
        how="left",
        validate="many_to_one",
    )
    portfolio_totals["bias"] = (
        portfolio_totals["forecast_total"] - portfolio_totals["actual_total"]
    )
    portfolio_totals["bias_percent"] = (
        portfolio_totals["bias"] / portfolio_totals["actual_total"] * 100
    )

    predictions["signed_error"] = predictions["prediction"] - predictions["actual"]
    predictions["absolute_error"] = predictions["signed_error"].abs()
    predictions["absolute_log_error"] = (
        np.log1p(predictions["prediction"].clip(lower=0))
        - np.log1p(predictions["actual"])
    ).abs()
    context_columns = [
        "date",
        "store_nbr",
        "family",
        "onpromotion",
        "holiday_event_available",
        "holiday_event_count",
        "holiday_transferred_event_count",
    ]
    covariates = prepared.train.loc[:, context_columns].drop_duplicates(
        ["date", "store_nbr", "family"]
    )
    error_analysis = predictions.merge(
        covariates,
        on=["date", "store_nbr", "family"],
        how="left",
        validate="many_to_one",
    )
    error_analysis = (
        error_analysis.sort_values(
            ["origin_date", "model", "absolute_error"],
            ascending=[True, True, False],
            kind="stable",
        )
        .groupby(["origin_date", "model"], sort=False)
        .head(25)
        .reset_index(drop=True)
    )

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = args.output_dir / f"run_{run_stamp}"
    destination.mkdir(parents=True, exist_ok=False)
    origin_metrics.to_csv(destination / "origin_model_metrics.csv", index=False)
    summary.to_csv(destination / "model_performance_summary.csv", index=False)
    baseline_comparison.to_csv(destination / "baseline_comparison.csv", index=False)
    portfolio_totals.to_csv(destination / "portfolio_totals.csv", index=False)
    predictions.to_csv(destination / "all_predictions.csv", index=False)
    error_analysis.to_csv(destination / "largest_errors_by_origin_model.csv", index=False)
    metadata = {
        "run_type": "multi_origin_historical_replay",
        "is_live_data": False,
        "data_source": "Kaggle Store Sales historical training CSV",
        "origin_dates": [origin.date().isoformat() for origin in origins],
        "horizon_days": config.horizon_days,
        "lgbm_estimators": config.lgbm_estimators,
        "lgbm_jobs": config.lgbm_jobs,
        "primary_metric": "RMSLE",
        "comparison_baseline": "seasonal_naive",
        "origin_model_rows": len(origin_metrics),
        "assumption": (
            "Historical promotions and mapped holiday records in each future "
            "window are treated as known at that simulated origin."
        ),
    }
    (destination / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    print("\nPerformance across replay origins (lower error is better):")
    print(summary.to_string(index=False))
    print(f"\nSaved multi-origin analysis under: {destination.resolve()}")


if __name__ == "__main__":
    main()
