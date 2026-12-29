"""Tests for forecasting from saved artifacts."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.forecasting import ForecastConfig, forecast_with_saved_models
from src.forecasting.models import (
    save_holt_winters_artifacts,
    save_lightgbm_artifact,
    save_seasonal_naive_artifact,
)


def _training_frame(days: int = 56) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=days, freq="D")
    frames = []
    for store_nbr, city in ((1, "Quito"), (2, "Cuenca")):
        for family, scale in (("GROCERY I", 2.0), ("BEVERAGES", 0.7)):
            day_numbers = np.arange(days)
            frames.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "store_nbr": store_nbr,
                        "family": family,
                        "sales": scale * (10 + day_numbers % 7) + day_numbers // 7,
                        "onpromotion": (day_numbers % 3 == 0).astype(int),
                        "city": city,
                        "state": city,
                        "type": "A",
                        "cluster": store_nbr,
                        "holiday_event_available": day_numbers % 14 == 0,
                        "holiday_event_count": np.where(
                            day_numbers % 14 == 0,
                            1,
                            np.nan,
                        ),
                        "holiday_transferred_event_count": np.where(
                            day_numbers % 14 == 0,
                            0,
                            np.nan,
                        ),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def _known_future(training: pd.DataFrame, horizon: int) -> pd.DataFrame:
    last_day = training["date"].max()
    series_context = training.loc[
        training["date"].eq(last_day)
    ].drop(columns="sales")
    future = []
    for offset, date in enumerate(
        pd.date_range(last_day + pd.Timedelta(days=1), periods=horizon, freq="D")
    ):
        daily = series_context.copy()
        daily["date"] = date
        daily["id"] = offset * len(daily) + np.arange(len(daily))
        future.append(daily)
    return pd.concat(future, ignore_index=True)


def test_saved_model_inference_covers_horizon_without_reading_future_sales(
    tmp_path,
) -> None:
    history = _training_frame()
    horizon = 7
    config = ForecastConfig(
        horizon_days=horizon,
        lgbm_estimators=5,
        lgbm_jobs=1,
    )
    models_dir = tmp_path / "models"
    save_seasonal_naive_artifact(
        history,
        models_dir / "seasonal_naive_weekday_state.json",
    )
    save_holt_winters_artifacts(
        history,
        models_dir / "holt_winters_weekly.json",
        config=config,
    )
    save_lightgbm_artifact(
        history,
        models_dir / "lightgbm_sales.txt",
        config=config,
    )
    first_future = history["date"].max() + pd.Timedelta(days=1)
    metadata = {
        "train_end": history["date"].max().date().isoformat(),
        "test_start": first_future.date().isoformat(),
        "test_end": (first_future + pd.Timedelta(days=horizon - 1)).date().isoformat(),
        "horizon_days": horizon,
        "holt_winters_alpha": config.holt_alpha,
        "holt_winters_beta": config.holt_beta,
        "holt_winters_gamma": config.holt_gamma,
        "holt_winters_damping": config.holt_damping,
    }
    (tmp_path / "run_metadata.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )
    future = _known_future(history, horizon)

    original = forecast_with_saved_models(history, future, tmp_path)
    changed_targets = future.copy()
    changed_targets["sales"] = 1_000_000
    changed = forecast_with_saved_models(history, changed_targets, tmp_path)

    assert len(original) == horizon * 2 * 2 * 3
    assert original.groupby("model")["date"].nunique().eq(horizon).all()
    assert set(original["model"]) == {
        "seasonal_naive",
        "holt_winters",
        "lightgbm",
    }
    assert original["prediction"].ge(0).all()
    pd.testing.assert_frame_equal(
        original[["model", "date", "store_nbr", "family", "prediction"]],
        changed[["model", "date", "store_nbr", "family", "prediction"]],
        check_exact=False,
        rtol=0,
        atol=1e-10,
    )
