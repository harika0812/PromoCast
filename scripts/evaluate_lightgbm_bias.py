"""Diagnose LightGBM bias and test training-only corrections on held-out origins."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import OilMissingStrategy, load_and_prepare  # noqa: E402
from src.forecasting import (  # noqa: E402
    ForecastConfig,
    apply_duan_smearing,
    apply_log_bias_offset,
    estimate_log_bias_offsets,
    prequential_log_bias_corrections,
    run_historical_replay,
)

DEFAULT_CALIBRATION_ORIGINS = (
    "2014-02-15",
    "2014-05-15",
    "2014-08-15",
    "2014-11-15",
)


def _latest_evaluation_run(root: Path) -> Path:
    metadata_paths = sorted(
        root.glob("run_*/run_metadata.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not metadata_paths:
        raise FileNotFoundError(f"No multi-origin evaluation run found under {root}.")
    return metadata_paths[0].parent


def _score(actual: pd.Series, prediction: pd.Series) -> dict[str, float]:
    truth = actual.to_numpy(dtype=float)
    forecast = prediction.to_numpy(dtype=float)
    error = forecast - truth
    log_error = np.log1p(forecast) - np.log1p(truth)
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "rmsle": float(np.sqrt(np.mean(np.square(log_error)))),
    }


def _bias_summary(
    frame: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    summary = (
        frame.groupby(group_columns, observed=False, dropna=False)
        .agg(
            observations=("actual", "size"),
            actual_total=("actual", "sum"),
            forecast_total=("prediction", "sum"),
            underforecast_rows=("underforecast", lambda values: values.gt(0).sum()),
            mean_absolute_error=("signed_error", lambda values: values.abs().mean()),
        )
        .reset_index()
    )
    summary["underforecast_amount"] = (
        summary["actual_total"] - summary["forecast_total"]
    )
    summary["bias_percent_of_actual"] = np.where(
        summary["actual_total"].gt(0),
        summary["underforecast_amount"] / summary["actual_total"] * 100,
        np.nan,
    )
    summary["underforecast_row_share"] = (
        summary["underforecast_rows"] / summary["observations"]
    )
    return summary


def _diagnostic_tables(
    predictions: pd.DataFrame,
    covariates: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    diagnostic = predictions.loc[predictions["model"].eq("lightgbm")].copy()
    diagnostic = diagnostic.merge(
        covariates,
        on=["date", "store_nbr", "family"],
        how="left",
        validate="many_to_one",
    )
    diagnostic["underforecast"] = diagnostic["actual"] - diagnostic["prediction"]
    diagnostic["signed_error"] = diagnostic["prediction"] - diagnostic["actual"]
    diagnostic["lead_day"] = (
        diagnostic["date"] - pd.to_datetime(diagnostic["origin_date"])
    ).dt.days
    diagnostic["weekday"] = diagnostic["date"].dt.day_name()
    diagnostic["holiday_status"] = np.where(
        diagnostic["holiday_event_available"].fillna(False),
        "mapped event",
        "no mapped event",
    )
    diagnostic["promotion_band"] = pd.cut(
        diagnostic["onpromotion"],
        bins=[-1, 0, 10, 50, np.inf],
        labels=["0", "1-10", "11-50", "51+"],
    ).astype("string")
    diagnostic["actual_sales_decile"] = (
        diagnostic.groupby("origin_date")["actual"]
        .transform(
            lambda values: pd.qcut(
                values.rank(method="first"),
                10,
                labels=False,
                duplicates="drop",
            )
            + 1
        )
        .astype("int8")
    )
    return {
        "bias_by_store.csv": _bias_summary(diagnostic, ["store_nbr"]).sort_values(
            "underforecast_amount",
            ascending=False,
        ),
        "bias_by_family.csv": _bias_summary(diagnostic, ["family"]).sort_values(
            "underforecast_amount",
            ascending=False,
        ),
        "bias_by_weekday.csv": _bias_summary(diagnostic, ["weekday"]),
        "bias_by_promotion_band.csv": _bias_summary(
            diagnostic,
            ["promotion_band"],
        ),
        "bias_by_holiday_status.csv": _bias_summary(
            diagnostic,
            ["holiday_status"],
        ),
        "bias_by_sales_decile.csv": _bias_summary(
            diagnostic,
            ["actual_sales_decile"],
        ),
        "bias_by_lead_day.csv": _bias_summary(diagnostic, ["lead_day"]),
    }


def _correction_metrics(
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    variants = [
        "lightgbm_original",
        "lightgbm_global_log_offset",
        "lightgbm_lead_log_offset",
        "lightgbm_duan_smearing",
        "lightgbm_rolling_log_offset",
        "lightgbm_rolling_lead_offset",
        "seasonal_naive",
    ]
    metric_rows: list[dict[str, Any]] = []
    portfolio_rows: list[dict[str, Any]] = []
    for (origin, variant), frame in predictions.groupby(
        ["origin_date", "model_variant"],
        sort=True,
    ):
        if variant not in variants:
            continue
        metric_rows.append(
            {
                "origin_date": origin,
                "model_variant": variant,
                "observations": len(frame),
                **_score(frame["actual"], frame["prediction"]),
            }
        )
        actual_total = frame.drop_duplicates(
            ["date", "store_nbr", "family"]
        )["actual"].sum()
        forecast_total = frame["prediction"].sum()
        portfolio_rows.append(
            {
                "origin_date": origin,
                "model_variant": variant,
                "actual_total": float(actual_total),
                "forecast_total": float(forecast_total),
                "forecast_bias": float(forecast_total - actual_total),
                "bias_percent": float(
                    (forecast_total - actual_total) / actual_total * 100
                ),
            }
        )
    metrics = pd.DataFrame(metric_rows)
    portfolio = pd.DataFrame(portfolio_rows)
    original_rmsle = metrics.loc[
        metrics["model_variant"].eq("lightgbm_original"),
        ["origin_date", "rmsle"],
    ].rename(columns={"rmsle": "original_lightgbm_rmsle"})
    baseline_rmsle = metrics.loc[
        metrics["model_variant"].eq("seasonal_naive"),
        ["origin_date", "rmsle"],
    ].rename(columns={"rmsle": "seasonal_naive_rmsle"})
    comparisons = (
        metrics.merge(original_rmsle, on="origin_date", validate="many_to_one")
        .merge(baseline_rmsle, on="origin_date", validate="many_to_one")
    )
    comparisons["beats_original_lightgbm"] = comparisons["rmsle"].lt(
        comparisons["original_lightgbm_rmsle"]
    )
    comparisons["beats_seasonal_naive"] = comparisons["rmsle"].lt(
        comparisons["seasonal_naive_rmsle"]
    )
    return metrics, portfolio, comparisons


def _variant_summary(
    metrics: pd.DataFrame,
    portfolio: pd.DataFrame,
    comparisons: pd.DataFrame,
) -> pd.DataFrame:
    summary = (
        metrics.groupby("model_variant", as_index=False)
        .agg(
            origins=("origin_date", "nunique"),
            mean_mae=("mae", "mean"),
            mean_rmse=("rmse", "mean"),
            mean_rmsle=("rmsle", "mean"),
            median_rmsle=("rmsle", "median"),
        )
    )
    wins = (
        comparisons.groupby("model_variant")
        .agg(
            origins_better_than_original=("beats_original_lightgbm", "sum"),
            origins_better_than_seasonal_naive=("beats_seasonal_naive", "sum"),
        )
        .reset_index()
    )
    bias = (
        portfolio.groupby("model_variant")["bias_percent"]
        .agg(mean_bias_percent="mean", mean_absolute_bias_percent=lambda s: s.abs().mean())
        .reset_index()
    )
    return (
        summary.merge(wins, on="model_variant", validate="one_to_one")
        .merge(bias, on="model_variant", validate="one_to_one")
        .sort_values(["mean_rmsle", "model_variant"], kind="stable")
        .reset_index(drop=True)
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
        "--evaluation-dir",
        type=Path,
        help="Eight-origin run directory; defaults to the latest multi-origin run.",
    )
    parser.add_argument(
        "--calibration-origins",
        nargs="+",
        default=list(DEFAULT_CALIBRATION_ORIGINS),
        help="Earlier origins used only to estimate correction offsets.",
    )
    parser.add_argument(
        "--calibration-run-dir",
        type=Path,
        help="Reuse saved earlier calibration forecasts instead of retraining them.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "forecasting" / "bias_analysis",
        help="Root directory for diagnostic and correction results.",
    )
    parser.add_argument("--lgbm-jobs", type=int, default=4)
    args = parser.parse_args()

    evaluation_dir = args.evaluation_dir or _latest_evaluation_run(
        PROJECT_ROOT / "artifacts" / "forecasting" / "multi_origin"
    )
    metadata = json.loads(
        (evaluation_dir / "run_metadata.json").read_text(encoding="utf-8")
    )
    horizon_days = int(metadata["horizon_days"])
    estimators = int(metadata["lgbm_estimators"])
    evaluation_origins = [pd.Timestamp(value).normalize() for value in metadata["origin_dates"]]
    calibration_origins = [
        pd.Timestamp(value).normalize() for value in args.calibration_origins
    ]
    if max(
        origin + pd.Timedelta(days=horizon_days)
        for origin in calibration_origins
    ) >= min(evaluation_origins):
        parser.error(
            "Every calibration window must end before the earliest evaluation origin."
        )

    print(f"Using untouched evaluation run: {evaluation_dir}", flush=True)
    print("Loading and validating source data.", flush=True)
    prepared = load_and_prepare(
        args.data_dir,
        oil_strategy=OilMissingStrategy.KEEP_MISSING_WITH_FLAG,
    )
    config = ForecastConfig(
        horizon_days=horizon_days,
        lgbm_estimators=estimators,
        lgbm_jobs=args.lgbm_jobs,
    )

    if args.calibration_run_dir:
        calibration_metadata = json.loads(
            (args.calibration_run_dir / "run_metadata.json").read_text(
                encoding="utf-8"
            )
        )
        if Path(calibration_metadata["evaluation_run"]).resolve() != evaluation_dir.resolve():
            parser.error(
                "The saved calibration run was produced for a different "
                "multi-origin evaluation."
            )
        calibration_predictions = pd.read_csv(
            args.calibration_run_dir / "calibration_predictions.csv",
            parse_dates=["origin_date", "date"],
        )
        calibration_origins = [
            pd.Timestamp(value).normalize()
            for value in calibration_metadata["calibration_origins"]
        ]
        print(
            f"Reusing earlier calibration predictions from "
            f"{args.calibration_run_dir}.",
            flush=True,
        )
    else:
        calibration_parts: list[pd.DataFrame] = []
        for index, origin in enumerate(calibration_origins, start=1):
            print(
                f"[calibration {index}/{len(calibration_origins)}] "
                f"origin {origin.date()}",
                flush=True,
            )
            result = run_historical_replay(
                prepared.train,
                origin_date=origin,
                config=config,
            )
            forecasts = result.predictions.loc[
                result.predictions["model"].eq("lightgbm"),
                ["date", "store_nbr", "family", "actual", "prediction"],
            ].copy()
            forecasts.insert(0, "origin_date", origin)
            forecasts["lead_day"] = (
                forecasts["date"] - forecasts["origin_date"]
            ).dt.days
            calibration_parts.append(forecasts)
        calibration_predictions = pd.concat(calibration_parts, ignore_index=True)
    global_offset, lead_offsets, smearing_factor = estimate_log_bias_offsets(
        calibration_predictions
    )

    print("Analyzing the saved eight-origin predictions.", flush=True)
    original_predictions = pd.read_csv(
        evaluation_dir / "all_predictions.csv",
        parse_dates=["date"],
    )
    original_predictions["origin_date"] = pd.to_datetime(
        original_predictions["origin_date"]
    )
    covariates = prepared.train.loc[
        :,
        [
            "date",
            "store_nbr",
            "family",
            "onpromotion",
            "holiday_event_available",
            "holiday_event_count",
            "holiday_transferred_event_count",
        ],
    ].drop_duplicates(["date", "store_nbr", "family"])
    diagnostics = _diagnostic_tables(original_predictions, covariates)

    evaluation = original_predictions.loc[
        original_predictions["model"].isin(["lightgbm", "seasonal_naive"])
    ].copy()
    evaluation["lead_day"] = (
        evaluation["date"] - evaluation["origin_date"]
    ).dt.days
    lightgbm_rows = evaluation.loc[evaluation["model"].eq("lightgbm")].copy()
    variants = [
        ("lightgbm_original", lightgbm_rows["prediction"]),
        (
            "lightgbm_global_log_offset",
            apply_log_bias_offset(lightgbm_rows["prediction"], global_offset),
        ),
        (
            "lightgbm_lead_log_offset",
            apply_log_bias_offset(
                lightgbm_rows["prediction"],
                lightgbm_rows["lead_day"].map(lead_offsets),
            ),
        ),
        (
            "lightgbm_duan_smearing",
            apply_duan_smearing(lightgbm_rows["prediction"], smearing_factor),
        ),
    ]
    corrected_parts: list[pd.DataFrame] = []
    for variant, values in variants:
        part = lightgbm_rows.loc[
            :, ["origin_date", "date", "store_nbr", "family", "actual"]
        ].copy()
        part["model_variant"] = variant
        part["prediction"] = values.to_numpy(dtype=float)
        corrected_parts.append(part)
    rolling_predictions, rolling_schedule = prequential_log_bias_corrections(
        calibration_predictions,
        lightgbm_rows.loc[
            :,
            [
                "origin_date",
                "date",
                "lead_day",
                "store_nbr",
                "family",
                "actual",
                "prediction",
            ],
        ],
    )
    corrected_parts.append(rolling_predictions)
    baseline = evaluation.loc[evaluation["model"].eq("seasonal_naive")].copy()
    baseline = baseline.loc[
        :, ["origin_date", "date", "store_nbr", "family", "actual", "prediction"]
    ].rename(columns={"model": "model_variant"})
    baseline["model_variant"] = "seasonal_naive"
    corrected_parts.append(baseline)
    corrected_predictions = pd.concat(corrected_parts, ignore_index=True)

    correction_metrics, portfolio, comparisons = _correction_metrics(
        corrected_predictions
    )
    summary = _variant_summary(correction_metrics, portfolio, comparisons)
    offsets = [
        {
            "correction": "global_log_offset",
            "lead_day": None,
            "offset": global_offset,
            "sales_scale_multiplier": float(np.exp(global_offset)),
            "calibration_rows": len(calibration_predictions),
        },
        {
            "correction": "duan_smearing",
            "lead_day": None,
            "offset": None,
            "sales_scale_multiplier": smearing_factor,
            "calibration_rows": len(calibration_predictions),
        },
        *[
            {
                "correction": "lead_day_log_offset",
                "lead_day": int(lead_day),
                "offset": float(offset),
                "sales_scale_multiplier": float(np.exp(offset)),
                "calibration_rows": int(
                    calibration_predictions["lead_day"].eq(lead_day).sum()
                ),
            }
            for lead_day, offset in lead_offsets.items()
        ],
    ]

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = args.output_dir / f"run_{run_stamp}"
    destination.mkdir(parents=True, exist_ok=False)
    calibration_predictions.to_csv(
        destination / "calibration_predictions.csv",
        index=False,
    )
    pd.DataFrame(offsets).to_csv(destination / "calibration_offsets.csv", index=False)
    rolling_schedule.to_csv(
        destination / "rolling_calibration_schedule.csv",
        index=False,
    )
    for filename, table in diagnostics.items():
        table.to_csv(destination / filename, index=False)
    correction_metrics.to_csv(
        destination / "correction_metrics_by_origin.csv",
        index=False,
    )
    portfolio.to_csv(destination / "correction_portfolio_bias.csv", index=False)
    comparisons.to_csv(
        destination / "correction_baseline_comparison.csv",
        index=False,
    )
    summary.to_csv(destination / "correction_summary.csv", index=False)
    (destination / "run_metadata.json").write_text(
        json.dumps(
            {
                "evaluation_run": str(evaluation_dir),
                "evaluation_origins": metadata["origin_dates"],
                "calibration_origins": [
                    origin.date().isoformat() for origin in calibration_origins
                ],
                "horizon_days": horizon_days,
                "lgbm_estimators": estimators,
                "earlier_calibration_actuals_used_for_correction": True,
                "current_or_future_evaluation_actuals_used_for_own_correction": False,
                "rolling_corrections_use_only_prior_evaluation_outcomes": True,
                "corrections": {
                    "global_log_offset": (
                        "Mean log1p(actual)-log1p(prediction) across earlier "
                        "out-of-time calibration windows."
                    ),
                    "lead_day_log_offset": (
                        "Mean log1p residual separately for each lead day, "
                        "estimated only from earlier calibration windows."
                    ),
                    "duan_smearing": (
                        "Mean exp(log1p(actual)-log1p(prediction)) from earlier "
                        "out-of-time calibration windows."
                    ),
                    "rolling_log_offsets": (
                        "The same residual calibration is refit before each "
                        "origin using only completed earlier windows."
                    ),
                },
                "sales_bias_sign": (
                    "Positive underforecast_amount means actual exceeds forecast; "
                    "negative forecast_bias_percent means portfolio underforecast."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\nCalibration offsets:")
    print(pd.DataFrame(offsets).head(6).to_string(index=False))
    print("\nCorrection comparison across untouched evaluation periods:")
    print(summary.to_string(index=False))
    print(f"\nSaved diagnostics under: {destination.resolve()}")


if __name__ == "__main__":
    main()
