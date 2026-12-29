"""Compare saved model errors by group and create interactive evaluation plots."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.forecasting.evaluation import save_forecast_evaluation  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backtest-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "forecasting" / "backtest",
        help="Directory containing saved validation predictions and group metrics.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "forecasting" / "evaluation",
        help="Directory for group comparisons and interactive visualizations.",
    )
    args = parser.parse_args()

    predictions = pd.read_csv(
        args.backtest_dir / "validation_predictions.csv",
        parse_dates=["date"],
    )
    group_metrics = pd.read_csv(args.backtest_dir / "group_metrics.csv")
    comparison, wins = save_forecast_evaluation(
        predictions,
        group_metrics,
        args.output_dir,
    )
    print("Groups with lower RMSLE than LightGBM:")
    print(
        comparison.groupby("group_type")[
            [
                "lightgbm_minus_holt_winters",
                "lightgbm_minus_seasonal_naive",
            ]
        ]
        .apply(lambda frame: frame.gt(0).sum())
        .to_string()
    )
    print("Lowest-RMSLE model counts by grouping:")
    print(wins.to_string(index=False))
    print(f"Saved evaluation outputs under: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
