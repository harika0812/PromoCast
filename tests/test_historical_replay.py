"""Tests for forecast replay at a chosen historical origin."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data import DataValidationError
from src.forecasting import (
    ForecastConfig,
    run_historical_replay,
    summarize_origin_metrics,
)
from tests.test_forecasting import _series_frame


def test_historical_replay_uses_requested_origin_and_later_outcomes() -> None:
    frame = _series_frame(days=56)
    result = run_historical_replay(
        frame,
        origin_date="2020-02-10",
        config=ForecastConfig(horizon_days=7, lgbm_estimators=5, lgbm_jobs=1),
    )

    assert result.training_end == pd.Timestamp("2020-02-10")
    assert result.validation_start == pd.Timestamp("2020-02-11")
    assert result.validation_end == pd.Timestamp("2020-02-17")
    assert result.predictions["actual"].notna().all()
    assert set(result.metrics["model"]) == {
        "seasonal_naive",
        "holt_winters",
        "lightgbm",
    }


def test_historical_replay_rejects_an_unavailable_horizon() -> None:
    frame = _series_frame(days=20)

    with pytest.raises(DataValidationError, match="does not contain every day"):
        run_historical_replay(
            frame,
            origin_date="2020-01-18",
            config=ForecastConfig(horizon_days=7, lgbm_estimators=2, lgbm_jobs=1),
        )


def test_origin_summary_counts_model_wins_against_seasonal_naive() -> None:
    metrics = pd.DataFrame(
        [
            ("2020-01-01", "lightgbm", 2.0, 3.0, 0.3),
            ("2020-01-01", "holt_winters", 2.5, 3.5, 0.4),
            ("2020-01-01", "seasonal_naive", 3.0, 4.0, 0.5),
            ("2020-02-01", "lightgbm", 3.0, 4.0, 0.6),
            ("2020-02-01", "holt_winters", 2.0, 3.0, 0.4),
            ("2020-02-01", "seasonal_naive", 2.5, 3.5, 0.5),
        ],
        columns=["origin_date", "model", "mae", "rmse", "rmsle"],
    )

    summary = summarize_origin_metrics(metrics).set_index("model")

    assert summary.loc["lightgbm", "origins_better_than_seasonal_naive"] == 1
    assert summary.loc["lightgbm", "best_rmsle_origins"] == 1
    assert summary.loc["holt_winters", "best_rmsle_origins"] == 1
    assert summary.loc["seasonal_naive", "origins_better_than_seasonal_naive"] == 0
