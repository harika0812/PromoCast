"""Run the fixed-origin forecasting comparison and save evaluation/model outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import (  # noqa: E402
    OilMissingStrategy,
    load_raw_datasets,
    prepare_forecasting_data,
)
from src.forecasting import ForecastConfig, run_model_backtest  # noqa: E402
from src.forecasting.models import (  # noqa: E402
    save_backtest_result,
    save_holt_winters_artifacts,
    save_lightgbm_artifact,
    save_seasonal_naive_artifact,
)


def _validate_test_horizon(train, test) -> int:
    train_dates = train["date"].drop_duplicates().sort_values()
    test_dates = test["date"].drop_duplicates().sort_values()
    if test_dates.empty:
        raise ValueError("The test dataset contains no forecast dates.")
    if train_dates.max() + pd.Timedelta(days=1) != test_dates.min():
        raise ValueError("Test dates must begin the day after the last training date.")
    expected_dates = pd.date_range(
        test_dates.min(),
        test_dates.max(),
        freq="D",
    )
    if not pd.DatetimeIndex(test_dates).equals(expected_dates):
        raise ValueError("Test dates must form a continuous daily forecast horizon.")

    series_keys = ["store_nbr", "family"]
    expected_series = set(
        train.loc[:, series_keys].drop_duplicates().itertuples(index=False, name=None)
    )
    if len(test) != len(expected_series) * len(test_dates):
        raise ValueError("Test rows do not contain the full expected store/family grid.")
    for date, daily in test.groupby("date", sort=False):
        actual_series = set(
            daily.loc[:, series_keys].itertuples(index=False, name=None)
        )
        if actual_series != expected_series:
            raise ValueError(
                f"Test date {date.date()} is missing or adds store/family series."
            )
    return len(test_dates)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw",
        help="Directory containing the six original CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "forecasting",
        help="Directory for metrics, predictions, and fitted model artifacts.",
    )
    parser.add_argument("--lgbm-estimators", type=int, default=100)
    parser.add_argument("--lgbm-jobs", type=int, default=4)
    args = parser.parse_args()

    print("Loading the six source datasets and validating the forecast horizon.", flush=True)
    datasets = load_raw_datasets(args.data_dir)
    horizon_days = _validate_test_horizon(datasets["train"], datasets["test"])
    print(f"Detected a {horizon_days}-day test horizon.", flush=True)
    prepared = prepare_forecasting_data(
        datasets,
        oil_strategy=OilMissingStrategy.KEEP_MISSING_WITH_FLAG,
    )
    config = ForecastConfig(
        horizon_days=horizon_days,
        lgbm_estimators=args.lgbm_estimators,
        lgbm_jobs=args.lgbm_jobs,
    )

    print("Running fixed-origin holdout comparison for all three models.", flush=True)
    result = run_model_backtest(prepared.train, config=config)
    save_backtest_result(result, args.output_dir / "backtest")

    models_dir = args.output_dir / "models"
    print("Saving seasonal-naive and Holt-Winters model states.", flush=True)
    save_seasonal_naive_artifact(
        prepared.train,
        models_dir / "seasonal_naive_weekday_state.json",
    )
    save_holt_winters_artifacts(
        prepared.train,
        models_dir / "holt_winters_weekly.json",
        config=config,
    )
    save_lightgbm_artifact(
        prepared.train,
        models_dir / "lightgbm_sales.txt",
        config=config,
    )
    print("Saved the LightGBM model and metadata.", flush=True)
    metadata = {
        "train_start": datasets["train"]["date"].min().date().isoformat(),
        "train_end": datasets["train"]["date"].max().date().isoformat(),
        "test_start": datasets["test"]["date"].min().date().isoformat(),
        "test_end": datasets["test"]["date"].max().date().isoformat(),
        "horizon_days": horizon_days,
        "validation_start": result.validation_start.date().isoformat(),
        "validation_end": result.validation_end.date().isoformat(),
        "lightgbm_estimators": config.lgbm_estimators,
        "lightgbm_jobs": config.lgbm_jobs,
        "lightgbm_learning_rate": config.lgbm_learning_rate,
        "lightgbm_num_leaves": config.lgbm_num_leaves,
        "holt_winters_alpha": config.holt_alpha,
        "holt_winters_beta": config.holt_beta,
        "holt_winters_gamma": config.holt_gamma,
        "holt_winters_damping": config.holt_damping,
        "evaluation_metric": "RMSLE",
        "best_model_by_validation_rmsle": str(result.metrics.iloc[0]["model"]),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    print(f"Training dates: {metadata['train_start']} through {metadata['train_end']}")
    print(f"Test dates: {metadata['test_start']} through {metadata['test_end']}")
    print(f"Validation dates: {metadata['validation_start']} through {metadata['validation_end']}")
    print(f"Forecast horizon: {horizon_days} days")
    print(result.metrics.to_string(index=False))
    print(f"Saved outputs under: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
