"""Training-only calibration helpers for LightGBM forecast bias analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.ingestion import DataValidationError


def estimate_log_bias_offsets(
    calibration_predictions: pd.DataFrame,
) -> tuple[float, pd.Series, float]:
    """Estimate global/lead log-residual offsets and a Duan smearing factor."""
    required = {"lead_day", "actual", "prediction"}
    missing = sorted(required - set(calibration_predictions.columns))
    if missing:
        raise DataValidationError(
            f"Calibration predictions are missing columns: {missing}"
        )
    values = calibration_predictions.loc[:, ["lead_day", "actual", "prediction"]]
    numeric = values.loc[:, ["actual", "prediction"]].apply(
        pd.to_numeric,
        errors="raise",
    )
    if numeric.isna().any(axis=None) or not np.isfinite(numeric.to_numpy()).all():
        raise DataValidationError("Calibration actuals and predictions must be finite.")
    if numeric["actual"].lt(0).any() or numeric["prediction"].lt(0).any():
        raise DataValidationError(
            "Calibration actuals and predictions must be nonnegative."
        )
    lead_days = pd.to_numeric(values["lead_day"], errors="raise")
    if lead_days.isna().any() or lead_days.lt(1).any():
        raise DataValidationError("Calibration lead days must be positive.")

    residual = np.log1p(numeric["actual"]) - np.log1p(numeric["prediction"])
    global_offset = float(residual.mean())
    lead_offsets = residual.groupby(lead_days).mean()
    smearing_factor = float(np.exp(residual).mean())
    return global_offset, lead_offsets, smearing_factor


def apply_log_bias_offset(
    predictions: pd.Series,
    offset: float | pd.Series,
) -> pd.Series:
    """Apply a historical log-space residual offset to nonnegative predictions."""
    values = pd.to_numeric(predictions, errors="raise")
    if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise DataValidationError("Predictions must be finite.")
    if values.lt(0).any():
        raise DataValidationError("Predictions must be nonnegative.")
    corrected = np.expm1(np.log1p(values) + offset)
    if isinstance(corrected, pd.Series):
        return corrected.clip(lower=0)
    return pd.Series(np.maximum(0.0, corrected), index=values.index)


def apply_duan_smearing(
    predictions: pd.Series,
    smearing_factor: float,
) -> pd.Series:
    """Apply a residual-derived smearing factor to the expm1 back-transform."""
    values = pd.to_numeric(predictions, errors="raise")
    if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise DataValidationError("Predictions must be finite.")
    if values.lt(0).any():
        raise DataValidationError("Predictions must be nonnegative.")
    if not np.isfinite(smearing_factor) or smearing_factor <= 0:
        raise ValueError("smearing_factor must be finite and positive.")
    return ((values + 1.0) * smearing_factor - 1.0).clip(lower=0)


def prequential_log_bias_corrections(
    calibration_predictions: pd.DataFrame,
    evaluation_predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply rolling residual corrections using only outcomes known by origin.

    After each evaluation window's corrected predictions are generated, its
    observed original-model residuals become eligible for later, non-overlapping
    origins.
    """
    required = {
        "origin_date",
        "date",
        "lead_day",
        "store_nbr",
        "family",
        "actual",
        "prediction",
    }
    for label, frame in (
        ("calibration", calibration_predictions),
        ("evaluation", evaluation_predictions),
    ):
        missing = sorted(required - set(frame.columns))
        if missing:
            raise DataValidationError(
                f"{label.title()} predictions are missing columns: {missing}"
            )
        for column in ("origin_date", "date"):
            if not pd.api.types.is_datetime64_any_dtype(frame[column].dtype):
                raise DataValidationError(
                    f"{label.title()} prediction {column} must be a datetime."
                )

    history = calibration_predictions.loc[:, sorted(required)].copy()
    if history.empty:
        raise DataValidationError("At least one calibration window is required.")
    if history.duplicated(["origin_date", "date", "store_nbr", "family"]).any():
        raise DataValidationError("Calibration predictions contain duplicate rows.")

    evaluation = evaluation_predictions.loc[:, sorted(required)].copy()
    if evaluation.duplicated(["origin_date", "date", "store_nbr", "family"]).any():
        raise DataValidationError("Evaluation predictions contain duplicate rows.")
    history_parts = [history]
    corrected_parts: list[pd.DataFrame] = []
    schedule: list[dict[str, object]] = []

    for origin, current in evaluation.groupby("origin_date", sort=True):
        origin = pd.Timestamp(origin)
        known_history = pd.concat(history_parts, ignore_index=True)
        if known_history["date"].max() >= origin:
            raise DataValidationError(
                f"Calibration data reaches or passes evaluation origin {origin.date()}."
            )
        offsets, lead_offsets, _ = estimate_log_bias_offsets(known_history)
        global_predictions = apply_log_bias_offset(
            current["prediction"],
            offsets,
        )
        day_adjustments = current["lead_day"].map(lead_offsets)
        if day_adjustments.isna().any():
            raise DataValidationError(
                f"Calibration history lacks lead-day residuals at {origin.date()}."
            )
        lead_predictions = apply_log_bias_offset(
            current["prediction"],
            day_adjustments,
        )
        for variant, values in (
            ("lightgbm_rolling_log_offset", global_predictions),
            ("lightgbm_rolling_lead_offset", lead_predictions),
        ):
            part = current.loc[
                :,
                [
                    "origin_date",
                    "date",
                    "store_nbr",
                    "family",
                    "actual",
                ],
            ].copy()
            part["model_variant"] = variant
            part["prediction"] = values.to_numpy(dtype=float)
            corrected_parts.append(part)
        schedule.append(
            {
                "origin_date": origin.date().isoformat(),
                "calibration_through": known_history["date"].max().date().isoformat(),
                "calibration_rows": len(known_history),
                "global_log_offset": offsets,
                "global_multiplier": float(np.exp(offsets)),
            }
        )

        # Current actuals become eligible only after this origin's correction
        # has been generated; only later origins can use these residuals.
        history_parts.append(current)

    return (
        pd.concat(corrected_parts, ignore_index=True),
        pd.DataFrame(schedule),
    )
