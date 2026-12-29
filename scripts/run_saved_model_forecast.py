"""Generate competition-horizon forecasts from saved model artifacts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.forecasting.inference import (  # noqa: E402
    forecast_with_saved_models,
    load_forecast_inputs,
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
        "--artifact-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "forecasting",
        help="Directory containing saved models and run metadata.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "artifacts"
        / "forecasting"
        / "future_forecasts.csv",
        help="CSV file for predictions across the test horizon.",
    )
    args = parser.parse_args()

    print("Preparing historical sales and known future covariates.", flush=True)
    history, known_future = load_forecast_inputs(args.data_dir)
    print("Loading saved models and generating recursive forecasts.", flush=True)
    predictions = forecast_with_saved_models(
        history,
        known_future,
        args.artifact_dir,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    print(
        f"Saved {len(predictions):,} forecast rows across "
        f"{predictions['model'].nunique()} models to {args.output.resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
