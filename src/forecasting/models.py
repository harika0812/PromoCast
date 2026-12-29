"""Fixed-origin demand forecasts for PromoCast's store/family series."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.data.feature_engineering import (
    ROLLING_WINDOWS,
    SALES_LAGS,
    build_sales_features,
)
from src.data.ingestion import DataValidationError


SERIES_KEYS = ("store_nbr", "family")
CONTEXT_COLUMNS = (
    "date",
    "store_nbr",
    "family",
    "onpromotion",
    "city",
    "state",
    "type",
    "cluster",
    "holiday_event_available",
    "holiday_event_count",
    "holiday_transferred_event_count",
)
CATEGORICAL_FEATURES = ("store_nbr", "family", "city", "state", "type", "cluster")
FEATURE_COLUMNS = (
    "store_nbr",
    "family",
    "city",
    "state",
    "type",
    "cluster",
    "day",
    "day_of_week",
    "week",
    "month",
    "year",
    "is_weekend",
    "onpromotion",
    "is_on_promotion",
    "has_holiday_event",
    "holiday_event_count_feature",
    "holiday_transferred_event_count_feature",
    *(f"sales_lag_{lag}d" for lag in SALES_LAGS),
    *(f"sales_rolling_mean_{window}d" for window in ROLLING_WINDOWS),
)
MODEL_NAMES = ("seasonal_naive", "holt_winters", "lightgbm")


@dataclass(frozen=True)
class ForecastConfig:
    """Bounded training settings for reproducible model comparisons."""

    horizon_days: int = 16
    lgbm_estimators: int = 100
    lgbm_learning_rate: float = 0.05
    lgbm_num_leaves: int = 31
    lgbm_jobs: int = 4
    random_state: int = 42
    holt_alpha: float = 0.3
    holt_beta: float = 0.05
    holt_gamma: float = 0.1
    holt_damping: float = 0.98


@dataclass(frozen=True)
class BacktestResult:
    """Forecast predictions and aggregate/store/family evaluation results."""

    predictions: pd.DataFrame
    metrics: pd.DataFrame
    group_metrics: pd.DataFrame
    training_end: pd.Timestamp
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp
    horizon_days: int


def _validate_series_frame(frame: pd.DataFrame) -> None:
    required = {
        "date",
        *SERIES_KEYS,
        "sales",
        *CONTEXT_COLUMNS,
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise DataValidationError(
            f"Forecasting input is missing required columns: {missing}"
        )
    if not pd.api.types.is_datetime64_any_dtype(frame["date"].dtype):
        raise DataValidationError("Forecasting dates must be parsed datetimes.")
    if frame[["date", *SERIES_KEYS, "sales"]].isna().any(axis=None):
        raise DataValidationError("Forecasting dates, series keys, and sales cannot be null.")
    if not pd.api.types.is_numeric_dtype(frame["sales"].dtype):
        raise DataValidationError("Forecasting sales must be numeric.")
    if frame["sales"].lt(0).any():
        raise DataValidationError("RMSLE forecasts require nonnegative sales targets.")
    if frame.duplicated(["date", *SERIES_KEYS]).any():
        raise DataValidationError("Forecasting input has duplicate date/store/family rows.")


def _validation_window(
    frame: pd.DataFrame,
    horizon_days: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    if not isinstance(horizon_days, int) or isinstance(horizon_days, bool) or horizon_days < 1:
        raise ValueError("horizon_days must be a positive integer.")
    _validate_series_frame(frame)
    dates = pd.DatetimeIndex(frame["date"].drop_duplicates().sort_values())
    if len(dates) <= horizon_days:
        raise ValueError("The training history must be longer than the validation horizon.")
    validation_dates = dates[-horizon_days:]
    expected_dates = pd.date_range(
        validation_dates[0],
        periods=horizon_days,
        freq="D",
    )
    if not validation_dates.equals(expected_dates):
        raise DataValidationError("The selected validation horizon contains missing dates.")

    validation_start = validation_dates[0]
    training = frame.loc[frame["date"].lt(validation_start)].copy()
    validation = frame.loc[frame["date"].isin(validation_dates)].copy()
    if training.empty or training["date"].max() + pd.Timedelta(days=1) != validation_start:
        raise DataValidationError("Training must end the calendar day before validation.")

    expected_series = set(
        frame.loc[:, list(SERIES_KEYS)].drop_duplicates().itertuples(index=False, name=None)
    )
    for date, daily in validation.groupby("date", sort=False):
        observed_series = set(
            daily.loc[:, list(SERIES_KEYS)].itertuples(index=False, name=None)
        )
        if observed_series != expected_series:
            raise DataValidationError(
                f"Validation date {date.date()} does not contain every store/family series."
            )
    return training, validation, validation_dates


def _context_for_prediction(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(CONTEXT_COLUMNS) - set(frame.columns))
    if missing:
        raise DataValidationError(f"Forecast covariates are missing columns: {missing}")
    context = frame.loc[:, CONTEXT_COLUMNS].copy().reset_index(drop=True)
    if not pd.api.types.is_datetime64_any_dtype(context["date"].dtype):
        raise DataValidationError("Forecast covariate dates must be parsed datetimes.")
    if context[["date", *SERIES_KEYS]].isna().any(axis=None):
        raise DataValidationError("Forecast covariate dates and keys cannot be null.")
    if context.duplicated(["date", *SERIES_KEYS]).any():
        raise DataValidationError("Forecast covariates have duplicate date/store/family rows.")
    return context


def _historical_sales_index(history: pd.DataFrame) -> pd.Series:
    if history[["date", *SERIES_KEYS, "sales"]].isna().any(axis=None):
        raise DataValidationError("Forecast history must contain observed or predicted sales.")
    if history.duplicated(["date", *SERIES_KEYS]).any():
        raise DataValidationError("Forecast history has duplicate date/store/family rows.")
    return history.set_index([*SERIES_KEYS, "date"])["sales"]


def _add_calendar_and_known_features(features: pd.DataFrame) -> pd.DataFrame:
    dates = features["date"]
    features["day"] = dates.dt.day.astype("int8")
    features["day_of_week"] = dates.dt.day_of_week.astype("int8")
    features["week"] = dates.dt.isocalendar().week.astype("int16")
    features["month"] = dates.dt.month.astype("int8")
    features["year"] = dates.dt.year.astype("int16")
    features["is_weekend"] = dates.dt.day_of_week.ge(5)

    promotion_known = features["onpromotion"].notna()
    features["is_on_promotion"] = (
        features["onpromotion"]
        .gt(0)
        .where(promotion_known)
        .astype("boolean")
    )
    event_available = features["holiday_event_available"].fillna(False).astype(bool)
    features["has_holiday_event"] = event_available
    features["holiday_event_count_feature"] = (
        features["holiday_event_count"].where(event_available, 0)
    )
    features["holiday_transferred_event_count_feature"] = (
        features["holiday_transferred_event_count"].where(event_available, 0)
    )
    return features


def _prediction_features(
    history: pd.DataFrame,
    known_future: pd.DataFrame,
) -> pd.DataFrame:
    """Build one day's features from history only; never reads future targets."""
    features = _context_for_prediction(known_future)
    forecast_dates = features["date"].drop_duplicates()
    if len(forecast_dates) != 1:
        raise DataValidationError("Recursive prediction features must cover exactly one date.")
    forecast_date = pd.Timestamp(forecast_dates.iloc[0])
    if history.empty or history["date"].max() >= forecast_date:
        raise DataValidationError("Forecast history must end before its prediction date.")

    features = _add_calendar_and_known_features(features)
    sales_index = _historical_sales_index(history)
    for lag in SALES_LAGS:
        lookup = pd.MultiIndex.from_arrays(
            [
                features["store_nbr"].to_numpy(),
                features["family"].to_numpy(),
                (features["date"] - pd.Timedelta(days=lag)).to_numpy(),
            ],
            names=[*SERIES_KEYS, "date"],
        )
        features[f"sales_lag_{lag}d"] = sales_index.reindex(lookup).to_numpy()

    for window in ROLLING_WINDOWS:
        prior_values: list[np.ndarray] = []
        for lag in range(1, window + 1):
            lookup = pd.MultiIndex.from_arrays(
                [
                    features["store_nbr"].to_numpy(),
                    features["family"].to_numpy(),
                    (features["date"] - pd.Timedelta(days=lag)).to_numpy(),
                ],
                names=[*SERIES_KEYS, "date"],
            )
            prior_values.append(sales_index.reindex(lookup).to_numpy(dtype=float))
        values = np.vstack(prior_values)
        valid = np.isfinite(values)
        counts = valid.sum(axis=0)
        totals = np.where(valid, values, 0.0).sum(axis=0)
        means = np.full(len(features), np.nan, dtype=float)
        complete = counts == window
        means[complete] = totals[complete] / window
        features[f"sales_rolling_mean_{window}d"] = means
    return features


def _model_matrix(
    features: pd.DataFrame,
    categories: dict[str, pd.Index] | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.Index]]:
    matrix = features.loc[:, FEATURE_COLUMNS].copy()
    learned_categories: dict[str, pd.Index] = {}
    for column in CATEGORICAL_FEATURES:
        if categories is None:
            matrix[column] = matrix[column].astype("category")
            learned_categories[column] = matrix[column].cat.categories
        else:
            matrix[column] = pd.Categorical(
                matrix[column],
                categories=categories[column],
            )
    boolean_features = ("is_weekend", "has_holiday_event")
    for column in boolean_features:
        matrix[column] = matrix[column].fillna(False).astype("int8")
    for column in FEATURE_COLUMNS:
        if column in CATEGORICAL_FEATURES or column in boolean_features:
            continue
        values = pd.to_numeric(matrix[column], errors="raise")
        matrix[column] = values.to_numpy(dtype=np.float32, na_value=np.nan)
    matrix["is_on_promotion"] = matrix["is_on_promotion"].to_numpy(
        dtype=np.float32,
        na_value=np.nan,
    )
    return matrix, learned_categories if categories is None else categories


def _fit_lightgbm(
    training_features: pd.DataFrame,
    config: ForecastConfig,
) -> tuple[lgb.Booster, dict[str, pd.Index]]:
    matrix, categories = _model_matrix(training_features)
    parameters = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": config.lgbm_learning_rate,
        "num_leaves": config.lgbm_num_leaves,
        "max_bin": 127,
        "num_threads": config.lgbm_jobs,
        "seed": config.random_state,
        "verbosity": -1,
        "force_col_wise": True,
    }
    target = np.log1p(training_features["sales"].to_numpy(dtype=float))
    training_set = lgb.Dataset(
        matrix,
        label=target,
        categorical_feature=list(CATEGORICAL_FEATURES),
        free_raw_data=True,
    )
    model = lgb.train(
        parameters,
        training_set,
        num_boost_round=config.lgbm_estimators,
    )
    return model, categories


def _recursive_lightgbm_forecast(
    model: lgb.Booster,
    categories: dict[str, pd.Index],
    history: pd.DataFrame,
    known_future: pd.DataFrame,
) -> np.ndarray:
    forecast_dates = pd.DatetimeIndex(known_future["date"].drop_duplicates().sort_values())
    rolling_history = history.loc[
        history["date"].ge(forecast_dates[0] - pd.Timedelta(days=max(ROLLING_WINDOWS)))
    ].loc[:, ["date", *SERIES_KEYS, "sales"]].copy()
    prediction_parts: list[pd.DataFrame] = []
    for date in forecast_dates:
        daily_context = known_future.loc[known_future["date"].eq(date)].copy()
        features = _prediction_features(rolling_history, daily_context)
        matrix, _ = _model_matrix(features, categories)
        prediction = np.maximum(0.0, np.expm1(model.predict(matrix)))
        day_predictions = daily_context.loc[:, ["date", *SERIES_KEYS]].copy()
        day_predictions["sales"] = prediction
        prediction_parts.append(day_predictions)
        rolling_history = pd.concat(
            [rolling_history, day_predictions],
            ignore_index=True,
        )
        next_date = date + pd.Timedelta(days=1)
        rolling_history = rolling_history.loc[
            rolling_history["date"].ge(next_date - pd.Timedelta(days=max(ROLLING_WINDOWS)))
        ]
    return pd.concat(prediction_parts, ignore_index=True)["sales"].to_numpy()


def _seasonal_naive_forecast(
    history: pd.DataFrame,
    known_future: pd.DataFrame,
) -> np.ndarray:
    weekly_values = history.assign(weekday=history["date"].dt.day_of_week)
    weekly_values = (
        weekly_values.sort_values("date")
        .drop_duplicates([*SERIES_KEYS, "weekday"], keep="last")
        .set_index([*SERIES_KEYS, "weekday"])["sales"]
    )
    lookup = pd.MultiIndex.from_arrays(
        [
            known_future["store_nbr"].to_numpy(),
            known_future["family"].to_numpy(),
            known_future["date"].dt.day_of_week.to_numpy(),
        ],
        names=[*SERIES_KEYS, "weekday"],
    )
    prediction = weekly_values.reindex(lookup)
    if prediction.isna().any():
        raise DataValidationError(
            "Seasonal-naive forecast lacks a prior observed value for a series/weekday."
        )
    return prediction.to_numpy(dtype=float)


def _fit_holt_winters_state(
    series_history: pd.DataFrame,
    config: ForecastConfig,
) -> dict[str, Any]:
    """Fit fixed-parameter additive Holt-Winters while preserving missing dates."""
    ordered = series_history.sort_values("date")
    if len(ordered) < 14:
        raise DataValidationError("Holt-Winters needs at least 14 observations per series.")
    first_date = ordered["date"].min()
    last_date = ordered["date"].max()
    daily = (
        ordered.set_index("date")["sales"]
        .reindex(pd.date_range(first_date, last_date, freq="D"))
    )
    log_sales = np.log1p(daily)
    if log_sales.notna().sum() == 0:
        raise DataValidationError("Holt-Winters requires observed sales.")

    initialization_end = min(first_date + pd.Timedelta(days=27), last_date)
    initial = log_sales.loc[:initialization_end]
    initial_level = float(initial.mean())
    seasonal = np.zeros(7, dtype=float)
    for weekday in range(7):
        weekday_values = initial.loc[initial.index.day_of_week == weekday].dropna()
        if not weekday_values.empty:
            seasonal[weekday] = float(weekday_values.mean()) - initial_level
    seasonal -= seasonal.mean()

    first_week = initial.loc[
        initial.index < first_date + pd.Timedelta(days=7)
    ].mean()
    second_week = initial.loc[
        (initial.index >= first_date + pd.Timedelta(days=7))
        & (initial.index < first_date + pd.Timedelta(days=14))
    ].mean()
    trend = (
        float(second_week - first_week) / 7
        if pd.notna(first_week) and pd.notna(second_week)
        else 0.0
    )
    level = initial_level
    for date, value in log_sales.loc[log_sales.index > initialization_end].items():
        damped_trend = config.holt_damping * trend
        if pd.isna(value):
            level += damped_trend
            trend = damped_trend
            continue
        weekday = date.day_of_week
        seasonal_value = seasonal[weekday]
        updated_level = (
            config.holt_alpha * (float(value) - seasonal_value)
            + (1 - config.holt_alpha) * (level + damped_trend)
        )
        trend = (
            config.holt_beta * (updated_level - level)
            + (1 - config.holt_beta) * damped_trend
        )
        seasonal[weekday] = (
            config.holt_gamma * (float(value) - updated_level)
            + (1 - config.holt_gamma) * seasonal_value
        )
        level = updated_level
    return {
        "last_date": last_date.date().isoformat(),
        "level": float(level),
        "trend": float(trend),
        "seasonal_by_weekday": seasonal.tolist(),
        "observed_rows": int(log_sales.notna().sum()),
        "missing_calendar_dates": int(log_sales.isna().sum()),
    }


def _forecast_holt_winters_state(
    state: dict[str, Any],
    future_dates: pd.Series,
    config: ForecastConfig,
) -> np.ndarray:
    level = float(state["level"])
    trend = float(state["trend"])
    seasonal = np.asarray(state["seasonal_by_weekday"], dtype=float)
    predictions: list[float] = []
    for date in future_dates:
        damped_trend = config.holt_damping * trend
        log_prediction = level + damped_trend + seasonal[pd.Timestamp(date).day_of_week]
        predictions.append(max(0.0, float(np.expm1(log_prediction))))
        level += damped_trend
        trend = damped_trend
    return np.asarray(predictions, dtype=float)


def _holt_winters_forecast(
    history: pd.DataFrame,
    known_future: pd.DataFrame,
    config: ForecastConfig,
) -> tuple[np.ndarray, dict[tuple[Any, Any], dict[str, Any]]]:
    forecasts = np.full(len(known_future), np.nan, dtype=float)
    fitted_states: dict[tuple[Any, Any], dict[str, Any]] = {}
    positions = pd.Series(np.arange(len(known_future)), index=known_future.index)
    for key, future_series in known_future.groupby(list(SERIES_KEYS), sort=False):
        series_history = history.loc[
            history["store_nbr"].eq(key[0])
            & history["family"].eq(key[1])
        ]
        state = _fit_holt_winters_state(series_history, config)
        fitted_states[key] = state
        forecast_positions = positions.loc[future_series.index].to_numpy()
        forecasts[forecast_positions] = _forecast_holt_winters_state(
            state,
            future_series["date"],
            config,
        )
    if not np.isfinite(forecasts).all():
        raise RuntimeError("Holt-Winters did not produce finite forecasts for every series.")
    return forecasts, fitted_states


def _score_predictions(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Evaluation requires finite actual and predicted sales.")
    if (actual < 0).any():
        raise ValueError("RMSLE requires nonnegative actual sales.")
    predicted = np.maximum(predicted, 0.0)
    errors = predicted - actual
    log_errors = np.log1p(predicted) - np.log1p(actual)
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "rmsle": float(np.sqrt(np.mean(np.square(log_errors)))),
    }


def _metrics_by_group(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    groupings = (
        ("store", ["store_nbr"]),
        ("family", ["family"]),
        ("store_family", ["store_nbr", "family"]),
    )
    for group_name, group_columns in groupings:
        for values, frame in predictions.groupby(["model", *group_columns], sort=True):
            if not isinstance(values, tuple):
                values = (values,)
            model_name, *group_values = values
            scores = _score_predictions(
                frame["actual"].to_numpy(dtype=float),
                frame["prediction"].to_numpy(dtype=float),
            )
            rows.append(
                {
                    "model": model_name,
                    "group_type": group_name,
                    "group": "|".join(str(value) for value in group_values),
                    "observations": len(frame),
                    **scores,
                }
            )
    return pd.DataFrame(rows)


def run_model_backtest(
    training_data: pd.DataFrame,
    *,
    config: ForecastConfig = ForecastConfig(),
) -> BacktestResult:
    """Compare three forecasters on a fixed-origin final-N-day holdout.

    LightGBM is fit for one-day-ahead predictions and forecast recursively:
    each later day's sales lags use only previous forecasts and observed
    history. Validation targets are attached only after all predictions exist.
    """
    history, validation, validation_dates = _validation_window(
        training_data,
        config.horizon_days,
    )
    training_features = build_sales_features(history)
    known_future = _context_for_prediction(validation)
    actual_columns = ["date", *SERIES_KEYS, "sales"]
    if "id" in validation.columns:
        actual_columns.append("id")
    actuals = validation.loc[:, actual_columns].copy()

    naive_values = _seasonal_naive_forecast(history, known_future)
    hw_values, _ = _holt_winters_forecast(history, known_future, config)
    lightgbm_model, categories = _fit_lightgbm(training_features, config)
    lightgbm_values = _recursive_lightgbm_forecast(
        lightgbm_model,
        categories,
        history.loc[:, ["date", *SERIES_KEYS, "sales"]],
        known_future,
    )

    prediction_map = {
        "seasonal_naive": naive_values,
        "holt_winters": hw_values,
        "lightgbm": lightgbm_values,
    }
    forecast_parts: list[pd.DataFrame] = []
    for model_name, values in prediction_map.items():
        part = known_future.loc[:, ["date", *SERIES_KEYS]].copy()
        part["prediction"] = values
        part["model"] = model_name
        forecast_parts.append(part)
    predictions = pd.concat(forecast_parts, ignore_index=True).merge(
        actuals,
        on=["date", *SERIES_KEYS],
        how="left",
        validate="many_to_one",
    )
    if predictions["sales"].isna().any():
        raise DataValidationError("A forecast row did not match a held-out actual.")
    predictions = predictions.rename(columns={"sales": "actual"})

    metric_rows: list[dict[str, Any]] = []
    for model_name, frame in predictions.groupby("model", sort=False):
        scores = _score_predictions(
            frame["actual"].to_numpy(dtype=float),
            frame["prediction"].to_numpy(dtype=float),
        )
        metric_rows.append(
            {
                "model": model_name,
                "observations": len(frame),
                **scores,
            }
        )
    return BacktestResult(
        predictions=predictions.sort_values(
            ["model", "date", *SERIES_KEYS],
            kind="stable",
        ).reset_index(drop=True),
        metrics=pd.DataFrame(metric_rows).sort_values("rmsle").reset_index(drop=True),
        group_metrics=_metrics_by_group(predictions),
        training_end=history["date"].max(),
        validation_start=validation_dates[0],
        validation_end=validation_dates[-1],
        horizon_days=config.horizon_days,
    )


def save_backtest_result(result: BacktestResult, output_dir: str | Path) -> None:
    """Persist reproducible CSV evaluation outputs."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    result.predictions.to_csv(destination / "validation_predictions.csv", index=False)
    result.metrics.to_csv(destination / "model_metrics.csv", index=False)
    result.group_metrics.to_csv(destination / "group_metrics.csv", index=False)
    metadata = {
        "training_end": result.training_end.date().isoformat(),
        "validation_start": result.validation_start.date().isoformat(),
        "validation_end": result.validation_end.date().isoformat(),
        "horizon_days": result.horizon_days,
        "metric_primary": "RMSLE",
        "best_model_by_validation_rmsle": (
            str(result.metrics.iloc[0]["model"]) if not result.metrics.empty else None
        ),
    }
    (destination / "backtest_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )


def save_lightgbm_artifact(
    training_data: pd.DataFrame,
    artifact_path: str | Path,
    *,
    config: ForecastConfig = ForecastConfig(),
) -> None:
    """Fit on all training data and save the LightGBM booster."""
    _validate_series_frame(training_data)
    features = build_sales_features(training_data)
    model, categories = _fit_lightgbm(features, config)
    destination = Path(artifact_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(destination))
    metadata = {
        "feature_columns": list(FEATURE_COLUMNS),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "categorical_values": {
            column: [value.item() if isinstance(value, np.generic) else value for value in values]
            for column, values in categories.items()
        },
        "target_transform": "log1p",
        "forecasting_method": "recursive_one_day_ahead",
        "estimators": config.lgbm_estimators,
        "learning_rate": config.lgbm_learning_rate,
        "num_leaves": config.lgbm_num_leaves,
        "random_state": config.random_state,
    }
    destination.with_name(destination.stem + "_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )


def save_holt_winters_artifacts(
    training_data: pd.DataFrame,
    artifact_path: str | Path,
    *,
    config: ForecastConfig = ForecastConfig(),
) -> None:
    """Save compact per-series additive Holt-Winters states as JSON."""
    _validate_series_frame(training_data)
    results: list[dict[str, Any]] = []
    for key, series in training_data.groupby(list(SERIES_KEYS), sort=False):
        results.append(
            {
                "store_nbr": int(key[0]),
                "family": str(key[1]),
                **_fit_holt_winters_state(series, config),
            }
        )
    destination = Path(artifact_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(
            {
                "model": "additive_holt_winters_log1p_weekly",
                "alpha": config.holt_alpha,
                "beta": config.holt_beta,
                "gamma": config.holt_gamma,
                "damping": config.holt_damping,
                "series": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def save_seasonal_naive_artifact(
    training_data: pd.DataFrame,
    artifact_path: str | Path,
) -> None:
    """Save each series' latest observed value per weekday as JSON."""
    _validate_series_frame(training_data)
    weekly_values = training_data.assign(
        weekday=training_data["date"].dt.day_of_week
    ).sort_values("date")
    weekly_values = weekly_values.drop_duplicates(
        [*SERIES_KEYS, "weekday"],
        keep="last",
    )
    state = [
        {
            "store_nbr": int(row.store_nbr),
            "family": str(row.family),
            "weekday": int(row.weekday),
            "sales": float(row.sales),
        }
        for row in weekly_values.itertuples(index=False)
    ]
    destination = Path(artifact_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(
            {
                "model": "latest_observed_sales_by_weekday",
                "seasonal_period_days": 7,
                "series": state,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
