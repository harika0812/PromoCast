"""Tests for fixed-origin forecasting and leakage-safe model comparisons."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import DataValidationError
from src.forecasting import ForecastConfig, run_model_backtest
from src.forecasting.models import (
    _fit_holt_winters_state,
    _forecast_holt_winters_state,
    _prediction_features,
    _score_predictions,
)


def _series_frame(days: int = 56) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=days, freq="D")
    frames = []
    for store_nbr, city in ((1, "Quito"), (2, "Cuenca")):
        for family, family_scale in (("GROCERY I", 2.0), ("BEVERAGES", 0.7)):
            day_numbers = np.arange(days)
            sales = (
                family_scale * (10 + store_nbr + day_numbers % 7)
                + (day_numbers // 7)
            )
            frames.append(
                pd.DataFrame(
                    {
                        "id": np.arange(days),
                        "date": dates,
                        "store_nbr": store_nbr,
                        "family": family,
                        "sales": sales,
                        "onpromotion": (day_numbers % 3 == 0).astype(int),
                        "city": city,
                        "state": city,
                        "type": "A",
                        "cluster": store_nbr,
                        "holiday_event_available": day_numbers % 14 == 0,
                        "holiday_event_count": np.where(day_numbers % 14 == 0, 1, np.nan),
                        "holiday_transferred_event_count": np.where(
                            day_numbers % 14 == 0, 0, np.nan
                        ),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def test_fixed_origin_backtest_scores_all_models_and_groups() -> None:
    result = run_model_backtest(
        _series_frame(),
        config=ForecastConfig(
            horizon_days=7,
            lgbm_estimators=8,
            lgbm_jobs=1,
        ),
    )

    assert set(result.metrics["model"]) == {
        "seasonal_naive",
        "holt_winters",
        "lightgbm",
    }
    assert result.metrics["observations"].eq(28).all()
    assert set(result.group_metrics["group_type"]) == {
        "store",
        "family",
        "store_family",
    }
    assert result.validation_start == pd.Timestamp("2020-02-19")
    assert result.validation_end == pd.Timestamp("2020-02-25")
    assert result.training_end == pd.Timestamp("2020-02-18")
    assert result.predictions["prediction"].ge(0).all()
    assert np.isfinite(result.metrics[["mae", "rmse", "rmsle"]].to_numpy()).all()


def test_validation_actuals_do_not_change_fixed_origin_predictions() -> None:
    frame = _series_frame()
    config = ForecastConfig(horizon_days=7, lgbm_estimators=5, lgbm_jobs=1)
    original = run_model_backtest(frame, config=config)

    changed = frame.copy()
    validation_start = original.validation_start
    changed.loc[changed["date"].ge(validation_start), "sales"] += 100000
    changed_result = run_model_backtest(changed, config=config)

    columns = ["model", "date", "store_nbr", "family", "prediction"]
    pd.testing.assert_frame_equal(
        original.predictions[columns].reset_index(drop=True),
        changed_result.predictions[columns].reset_index(drop=True),
        check_exact=False,
        rtol=0,
        atol=1e-10,
    )


def test_prediction_features_use_only_prior_observations() -> None:
    frame = _series_frame(days=35)
    future_date = frame["date"].max()
    history = frame.loc[frame["date"].lt(future_date)]
    future = frame.loc[frame["date"].eq(future_date)].drop(columns="sales")
    features = _prediction_features(
        history.loc[:, ["date", "store_nbr", "family", "sales"]],
        future,
    )
    assert features["sales_lag_1d"].notna().all()
    assert features["sales_rolling_mean_7d"].notna().all()
    assert "sales" not in features.columns


def test_holt_winters_keeps_missing_calendar_dates_as_missing() -> None:
    series = _series_frame(days=42)
    series = series.loc[
        series["store_nbr"].eq(1) & series["family"].eq("GROCERY I")
    ]
    missing_date = series["date"].iloc[20]
    series = series.loc[series["date"].ne(missing_date)]

    state = _fit_holt_winters_state(series, ForecastConfig())
    forecast = _forecast_holt_winters_state(
        state,
        pd.Series(pd.date_range(series["date"].max() + pd.Timedelta(days=1), periods=3)),
        ForecastConfig(),
    )

    assert state["missing_calendar_dates"] == 1
    assert np.isfinite(forecast).all()


def test_backtest_rejects_missing_dates_or_series() -> None:
    frame = _series_frame()
    missing_validation_day = frame.loc[
        frame["date"].ne(frame["date"].max() - pd.Timedelta(days=3))
    ]
    with pytest.raises(DataValidationError, match="missing dates"):
        run_model_backtest(
            missing_validation_day,
            config=ForecastConfig(horizon_days=7, lgbm_estimators=2, lgbm_jobs=1),
        )

    incomplete = frame.drop(
        frame.loc[
            frame["date"].eq(frame["date"].max())
            & frame["store_nbr"].eq(1)
            & frame["family"].eq("GROCERY I")
        ].index
    )
    with pytest.raises(DataValidationError, match="every store/family"):
        run_model_backtest(
            incomplete,
            config=ForecastConfig(horizon_days=7, lgbm_estimators=2, lgbm_jobs=1),
        )


def test_rmsle_and_metrics_reject_negative_or_nonfinite_values() -> None:
    scores = _score_predictions(
        np.array([0.0, 3.0]),
        np.array([-2.0, 4.0]),
    )
    assert scores["rmsle"] >= 0
    with pytest.raises(ValueError, match="nonnegative"):
        _score_predictions(np.array([-1.0]), np.array([0.0]))
    with pytest.raises(ValueError, match="finite"):
        _score_predictions(np.array([1.0]), np.array([np.nan]))
