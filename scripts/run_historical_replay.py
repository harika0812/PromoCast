"""Replay a historical forecast origin and score predictions against outcomes."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import OilMissingStrategy, load_and_prepare  # noqa: E402
from src.forecasting import ForecastConfig, run_historical_replay  # noqa: E402
from src.forecasting.models import save_backtest_result  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw",
        help="Directory containing the six original CSV files.",
    )
    parser.add_argument(
        "--origin-date",
        default="2017-07-15",
        help="Last historical date available to the forecast (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--horizon-days",
        type=int,
        default=16,
        help="Number of following days to forecast and evaluate.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "forecasting" / "historical_replay",
        help="Root directory for replay predictions, metrics, and metadata.",
    )
    parser.add_argument("--lgbm-estimators", type=int, default=100)
    parser.add_argument("--lgbm-jobs", type=int, default=4)
    args = parser.parse_args()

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
    print(
        f"Running a {config.horizon_days}-day replay from origin "
        f"{args.origin_date}.",
        flush=True,
    )
    result = run_historical_replay(
        prepared.train,
        origin_date=args.origin_date,
        config=config,
    )

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = args.output_dir / (
        f"run_{result.training_end.date()}_{config.horizon_days}d_{run_stamp}"
    )
    save_backtest_result(result, destination)
    metadata = {
        "run_type": "historical_replay_simulation",
        "is_live_data": False,
        "data_source": "Kaggle Store Sales historical training CSV",
        "forecast_origin": result.training_end.date().isoformat(),
        "forecast_start": result.validation_start.date().isoformat(),
        "forecast_end": result.validation_end.date().isoformat(),
        "horizon_days": result.horizon_days,
        "lightgbm_estimators": config.lgbm_estimators,
        "primary_metric": "RMSLE",
        "best_model_by_replay_rmsle": str(result.metrics.iloc[0]["model"]),
        "known_future_covariate_assumption": (
            "Historical promotions and mapped holiday records are treated as "
            "known at the simulated forecast origin."
        ),
    }
    (destination / "replay_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    print(
        f"Replay period: {metadata['forecast_start']} through "
        f"{metadata['forecast_end']}"
    )
    print(result.metrics.to_string(index=False))
    print(f"Saved replay outputs under: {destination.resolve()}")


if __name__ == "__main__":
    main()
