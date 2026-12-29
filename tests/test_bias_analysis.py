"""Tests for historically estimated LightGBM bias corrections."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import DataValidationError
from src.forecasting import (
    apply_duan_smearing,
    apply_log_bias_offset,
    estimate_log_bias_offsets,
    prequential_log_bias_corrections,
)


def test_bias_offsets_are_estimated_from_calibration_residuals() -> None:
    predictions = pd.DataFrame(
        {
            "lead_day": [1, 1, 2, 2],
            "actual": [9.0, 19.0, 19.0, 39.0],
            "prediction": [4.0, 9.0, 9.0, 19.0],
        }
    )

    global_offset, lead_offsets, smearing_factor = estimate_log_bias_offsets(
        predictions
    )

    expected_residual = np.log1p(predictions["actual"]) - np.log1p(
        predictions["prediction"]
    )
    assert global_offset == pytest.approx(expected_residual.mean())
    assert lead_offsets.loc[1] == pytest.approx(expected_residual.iloc[:2].mean())
    assert lead_offsets.loc[2] == pytest.approx(expected_residual.iloc[2:].mean())
    assert smearing_factor == pytest.approx(np.exp(expected_residual).mean())


def test_corrections_are_prediction_only_and_clamp_at_zero() -> None:
    predictions = pd.Series([0.0, 9.0])

    corrected = apply_log_bias_offset(predictions, -2.0)
    smoothed = apply_duan_smearing(predictions, 1.5)

    assert corrected.iloc[0] == 0.0
    assert corrected.iloc[1] == pytest.approx(np.expm1(np.log1p(9.0) - 2.0))
    assert smoothed.tolist() == pytest.approx([0.5, 14.0])


def test_bias_calibration_rejects_invalid_rows() -> None:
    invalid = pd.DataFrame(
        {"lead_day": [1], "actual": [-1.0], "prediction": [0.0]}
    )

    with pytest.raises(DataValidationError, match="nonnegative"):
        estimate_log_bias_offsets(invalid)


def test_prequential_correction_does_not_use_current_or_future_actuals() -> None:
    calibration = pd.DataFrame(
        {
            "origin_date": pd.to_datetime(["2020-01-01", "2020-01-01"]),
            "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
            "lead_day": [1, 2],
            "store_nbr": [1, 1],
            "family": ["A", "A"],
            "actual": [12.0, 14.0],
            "prediction": [10.0, 10.0],
        }
    )
    evaluation = pd.DataFrame(
        {
            "origin_date": pd.to_datetime(
                ["2020-01-10", "2020-01-20", "2020-01-20"]
            ),
            "date": pd.to_datetime(
                ["2020-01-11", "2020-01-21", "2020-01-22"]
            ),
            "lead_day": [1, 1, 2],
            "store_nbr": [1, 1, 1],
            "family": ["A", "A", "A"],
            "actual": [15.0, 16.0, 18.0],
            "prediction": [10.0, 10.0, 10.0],
        }
    )

    original, schedule = prequential_log_bias_corrections(
        calibration,
        evaluation,
    )
    changed = evaluation.copy()
    changed.loc[changed["origin_date"].eq(pd.Timestamp("2020-01-10")), "actual"] = 1500
    changed_result, _ = prequential_log_bias_corrections(calibration, changed)

    first_origin = original["origin_date"].eq(pd.Timestamp("2020-01-10"))
    changed_first_origin = changed_result["origin_date"].eq(
        pd.Timestamp("2020-01-10")
    )
    pd.testing.assert_series_equal(
        original.loc[first_origin, "prediction"].reset_index(drop=True),
        changed_result.loc[changed_first_origin, "prediction"].reset_index(drop=True),
    )
    assert schedule.loc[0, "calibration_through"] == "2020-01-03"
