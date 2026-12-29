"""Inference with the saved PromoCast model artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.data.ingestion import DataValidationError
from src.data.preprocessing import OilMissingStrategy, load_and_prepare
from src.forecasting.models import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    ROLLING_WINDOWS,
    SERIES_KEYS,
    ForecastConfig,
    _context_for_prediction,
    _forecast_holt_winters_state,
    _recursive_lightgbm_forecast,
    _seasonal_naive_forecast,
)


def load_forecast_inputs(
    data_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare source data and return only the trailing history and known horizon."""
    prepared = load_and_prepare(
        data_dir,
        oil_strategy=OilMissingStrategy.KEEP_MISSING_WITH_FLAG,
    )
    future_dates = pd.DatetimeIndex(
        prepared.test["date"].drop_duplicates().sort_values()
    )
    if future_dates.empty:
        raise DataValidationError("The test dataset contains no forecast dates.")
    history_start = future_dates[0] - pd.Timedelta(days=max(ROLLING_WINDOWS))
    history = prepared.train.loc[
        prepared.train["date"].ge(history_start)
    ].copy()
    if history.empty:
        raise DataValidationError("No training history is available for forecast features.")
    return history, prepared.test.copy()


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required forecasting artifact was not found: {path}")
    with path.open(encoding="utf-8") as artifact_file:
        return json.load(artifact_file)


def _validate_forecast_inputs(
    history: pd.DataFrame,
    known_future: pd.DataFrame,
    metadata: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    required_history = {"date", *SERIES_KEYS, "sales"}
    missing_history = sorted(required_history - set(history.columns))
    if missing_history:
        raise DataValidationError(
            f"Forecast history is missing required columns: {missing_history}"
        )
    if not pd.api.types.is_datetime64_any_dtype(history["date"].dtype):
        raise DataValidationError("Forecast history dates must be parsed datetimes.")
    if history[["date", *SERIES_KEYS, "sales"]].isna().any(axis=None):
        raise DataValidationError("Forecast history cannot contain null dates, keys, or sales.")
    if history.duplicated(["date", *SERIES_KEYS]).any():
        raise DataValidationError("Forecast history has duplicate date/store/family rows.")
    if history["sales"].lt(0).any():
        raise DataValidationError("Forecast history sales must be nonnegative.")

    context = _context_for_prediction(known_future)
    forecast_dates = pd.DatetimeIndex(context["date"].drop_duplicates().sort_values())
    horizon_days = metadata.get("horizon_days")
    if not isinstance(horizon_days, int) or horizon_days < 1:
        raise DataValidationError("Saved run metadata has an invalid forecast horizon.")
    expected_dates = pd.date_range(
        forecast_dates[0],
        periods=horizon_days,
        freq="D",
    )
    if len(forecast_dates) != horizon_days or not forecast_dates.equals(expected_dates):
        raise DataValidationError(
            "Known future inputs do not match the saved continuous forecast horizon."
        )
    training_end = pd.Timestamp(metadata["train_end"])
    if history["date"].max() != training_end:
        raise DataValidationError(
            "Forecast history cutoff does not match the saved model training date."
        )
    if training_end + pd.Timedelta(days=1) != forecast_dates[0]:
        raise DataValidationError(
            "Forecast dates must begin the day after the model training cutoff."
        )
    if forecast_dates[0].date().isoformat() != metadata.get("test_start"):
        raise DataValidationError("Known future start does not match saved test metadata.")
    if forecast_dates[-1].date().isoformat() != metadata.get("test_end"):
        raise DataValidationError("Known future end does not match saved test metadata.")

    expected_series = set(
        history.loc[:, list(SERIES_KEYS)].drop_duplicates().itertuples(
            index=False,
            name=None,
        )
    )
    if not expected_series:
        raise DataValidationError("Forecast history contains no store/family series.")
    for date, daily in context.groupby("date", sort=False):
        observed_series = set(
            daily.loc[:, list(SERIES_KEYS)].itertuples(index=False, name=None)
        )
        if observed_series != expected_series:
            raise DataValidationError(
                f"Forecast date {date.date()} does not contain the full store/family grid."
            )
    if len(pd.DatetimeIndex(history["date"].drop_duplicates())) < 30:
        raise DataValidationError(
            "Forecast history must contain at least 30 distinct days for LightGBM features."
        )
    required_history_dates = pd.date_range(
        forecast_dates[0] - pd.Timedelta(days=30),
        periods=30,
        freq="D",
    )
    available_history_dates = pd.DatetimeIndex(
        history.loc[
            history["date"].isin(required_history_dates),
            "date",
        ].drop_duplicates().sort_values()
    )
    if not available_history_dates.equals(required_history_dates):
        raise DataValidationError(
            "Forecast history must include the complete 30 calendar days before the horizon."
        )
    recent_history = history.loc[history["date"].isin(required_history_dates)]
    for date, daily in recent_history.groupby("date", sort=False):
        observed_series = set(
            daily.loc[:, list(SERIES_KEYS)].itertuples(index=False, name=None)
        )
        if observed_series != expected_series:
            raise DataValidationError(
                f"Forecast history date {date.date()} lacks the full store/family grid."
            )
    return history, context, forecast_dates


def forecast_with_saved_models(
    history: pd.DataFrame,
    known_future: pd.DataFrame,
    artifact_dir: str | Path,
) -> pd.DataFrame:
    """Generate the saved models' forecasts using historical sales and known covariates.

    ``known_future`` may contain other columns, but model features are restricted
    to the explicit context allowlist; future sales are never read.
    """
    root = Path(artifact_dir)
    metadata = _read_json(root / "run_metadata.json")
    history, context, forecast_dates = _validate_forecast_inputs(
        history,
        known_future,
        metadata,
    )
    config = ForecastConfig(
        horizon_days=int(metadata["horizon_days"]),
        holt_alpha=float(metadata["holt_winters_alpha"]),
        holt_beta=float(metadata["holt_winters_beta"]),
        holt_gamma=float(metadata["holt_winters_gamma"]),
        holt_damping=float(metadata["holt_winters_damping"]),
    )

    lightgbm_metadata = _read_json(root / "models" / "lightgbm_sales_metadata.json")
    if lightgbm_metadata.get("feature_columns") != list(FEATURE_COLUMNS):
        raise DataValidationError("Saved LightGBM feature columns do not match this code.")
    if lightgbm_metadata.get("categorical_features") != list(CATEGORICAL_FEATURES):
        raise DataValidationError("Saved LightGBM categorical fields do not match this code.")
    raw_categories = lightgbm_metadata.get("categorical_values", {})
    if set(raw_categories) != set(CATEGORICAL_FEATURES):
        raise DataValidationError("Saved LightGBM categories are incomplete.")
    categories = {
        column: pd.Index(raw_categories[column])
        for column in CATEGORICAL_FEATURES
    }
    for column in CATEGORICAL_FEATURES:
        unknown = set(context[column].dropna().unique()) - set(categories[column])
        if unknown:
            raise DataValidationError(
                f"Known future {column} values are missing from the saved model: "
                f"{sorted(str(value) for value in unknown)}"
            )
    lightgbm_path = root / "models" / "lightgbm_sales.txt"
    if not lightgbm_path.is_file():
        raise FileNotFoundError(f"Required forecasting artifact was not found: {lightgbm_path}")
    lightgbm_model = lgb.Booster(model_file=str(lightgbm_path))
    if lightgbm_model.feature_name() != list(FEATURE_COLUMNS):
        raise DataValidationError("Saved LightGBM model feature names do not match this code.")
    lightgbm_forecast = _recursive_lightgbm_forecast(
        lightgbm_model,
        categories,
        history.loc[:, ["date", *SERIES_KEYS, "sales"]],
        context,
    )

    holt_artifact = _read_json(root / "models" / "holt_winters_weekly.json")
    if holt_artifact.get("model") != "additive_holt_winters_log1p_weekly":
        raise DataValidationError("Saved Holt-Winters artifact has an unexpected model type.")
    holt_states = {
        (state["store_nbr"], state["family"]): state
        for state in holt_artifact["series"]
    }

    naive_artifact = _read_json(
        root / "models" / "seasonal_naive_weekday_state.json"
    )
    if naive_artifact.get("model") != "latest_observed_sales_by_weekday":
        raise DataValidationError("Saved seasonal-naive artifact has an unexpected model type.")
    naive_state = pd.DataFrame(naive_artifact["series"])
    if naive_state.empty or naive_state.duplicated(
        ["store_nbr", "family", "weekday"]
    ).any():
        raise DataValidationError("Saved seasonal-naive weekday state is empty or duplicated.")
    naive_values = naive_state.set_index(
        ["store_nbr", "family", "weekday"]
    )["sales"]

    holt_values = np.full(len(context), np.nan, dtype=float)
    positions = pd.Series(np.arange(len(context)), index=context.index)
    for key, future_series in context.groupby(list(SERIES_KEYS), sort=False):
        state = holt_states.get(key)
        if state is None:
            raise DataValidationError(f"Saved Holt-Winters state is missing series {key}.")
        series_positions = positions.loc[future_series.index].to_numpy()
        holt_values[series_positions] = _forecast_holt_winters_state(
            state,
            future_series["date"],
            config,
        )
    if not np.isfinite(holt_values).all():
        raise DataValidationError("Holt-Winters did not forecast every future row.")

    naive_lookup = pd.MultiIndex.from_arrays(
        [
            context["store_nbr"].to_numpy(),
            context["family"].to_numpy(),
            context["date"].dt.day_of_week.to_numpy(),
        ],
        names=["store_nbr", "family", "weekday"],
    )
    naive_forecast = naive_values.reindex(naive_lookup)
    if naive_forecast.isna().any():
        raise DataValidationError("Saved seasonal-naive state lacks a series/weekday value.")

    output_base = context.loc[:, ["date", *SERIES_KEYS]].copy()
    if "id" in known_future.columns:
        output_base.insert(0, "id", known_future["id"].reset_index(drop=True))
    predictions: list[pd.DataFrame] = []
    for model_name, values in (
        ("seasonal_naive", naive_forecast.to_numpy(dtype=float)),
        ("holt_winters", holt_values),
        ("lightgbm", lightgbm_forecast),
    ):
        model_frame = output_base.copy()
        model_frame["model"] = model_name
        model_frame["prediction"] = values
        predictions.append(model_frame)
    result = pd.concat(predictions, ignore_index=True)
    if not np.isfinite(result["prediction"].to_numpy(dtype=float)).all():
        raise DataValidationError("Forecast output contains nonfinite predictions.")
    if result["prediction"].lt(0).any():
        raise DataValidationError("Forecast output contains negative predictions.")
    if len(forecast_dates) != config.horizon_days:
        raise DataValidationError("Forecast output horizon differs from saved configuration.")
    return result.sort_values(
        ["model", "date", *SERIES_KEYS],
        kind="stable",
    ).reset_index(drop=True)
