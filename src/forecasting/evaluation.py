"""Group comparisons and visualizations for saved fixed-origin forecasts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px

from src.forecasting.models import MODEL_NAMES, SERIES_KEYS


def compare_group_metrics(group_metrics: pd.DataFrame) -> pd.DataFrame:
    """Compare group RMSLE scores and mark each baseline's wins over LightGBM."""
    required = {"model", "group_type", "group", "rmsle"}
    missing = sorted(required - set(group_metrics.columns))
    if missing:
        raise ValueError(f"Group metrics are missing required columns: {missing}")
    if group_metrics.duplicated(["group_type", "group", "model"]).any():
        raise ValueError("Group metrics contain duplicate group/model rows.")
    if set(group_metrics["model"]) != set(MODEL_NAMES):
        raise ValueError("Group metrics must contain all three forecasting models.")
    scores = pd.to_numeric(group_metrics["rmsle"], errors="raise")
    if not np.isfinite(scores.to_numpy(dtype=float)).all() or scores.lt(0).any():
        raise ValueError("Group RMSLE values must be finite and nonnegative.")

    comparisons: list[pd.DataFrame] = []
    for group_type, frame in group_metrics.groupby("group_type", sort=True):
        wide = frame.pivot(index="group", columns="model", values="rmsle")
        if set(wide.columns) != set(MODEL_NAMES) or wide.isna().any(axis=None):
            raise ValueError(
                f"Every {group_type} group must have one score from each model."
            )
        wide = wide.loc[:, ["lightgbm", "holt_winters", "seasonal_naive"]]
        wide = wide.rename(
            columns={
                "lightgbm": "rmsle_lightgbm",
                "holt_winters": "rmsle_holt_winters",
                "seasonal_naive": "rmsle_seasonal_naive",
            }
        )
        wide.insert(0, "group_type", group_type)
        wide["best_model"] = wide[
            ["rmsle_lightgbm", "rmsle_holt_winters", "rmsle_seasonal_naive"]
        ].idxmin(axis=1).str.removeprefix("rmsle_")
        wide["lightgbm_minus_holt_winters"] = (
            wide["rmsle_lightgbm"] - wide["rmsle_holt_winters"]
        )
        wide["lightgbm_minus_seasonal_naive"] = (
            wide["rmsle_lightgbm"] - wide["rmsle_seasonal_naive"]
        )
        comparisons.append(wide.reset_index())
    return pd.concat(comparisons, ignore_index=True)


def _validate_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    required = {"date", *SERIES_KEYS, "model", "actual", "prediction"}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"Predictions are missing required columns: {missing}")
    frame = predictions.copy()
    if not pd.api.types.is_datetime64_any_dtype(frame["date"].dtype):
        frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    if frame[list(SERIES_KEYS)].isna().any(axis=None):
        raise ValueError("Prediction series keys cannot be null.")
    if set(frame["model"]) != set(MODEL_NAMES):
        raise ValueError("Predictions must contain all three forecasting models.")
    if frame.duplicated(["date", *SERIES_KEYS, "model"]).any():
        raise ValueError("Predictions contain duplicate date/series/model rows.")
    for column in ("actual", "prediction"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        values = frame[column].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Prediction column {column} must be finite and nonnegative.")

    key_columns = ["date", *SERIES_KEYS]
    model_counts = frame.groupby(key_columns, sort=False)["model"].nunique()
    if not model_counts.eq(len(MODEL_NAMES)).all():
        raise ValueError("Each date/series row must have forecasts from all three models.")
    actual_counts = frame.groupby(key_columns, sort=False)["actual"].nunique()
    if not actual_counts.eq(1).all():
        raise ValueError("Actual sales differ between model rows for the same date/series.")
    return frame


def _write_daily_actual_vs_predicted(
    predictions: pd.DataFrame,
    destination: Path,
) -> None:
    actual = predictions.drop_duplicates(["date", *SERIES_KEYS])
    actual_daily = actual.groupby("date", as_index=False)["actual"].sum()
    actual_daily = actual_daily.rename(columns={"actual": "sales"})
    actual_daily["series"] = "Actual"

    forecast_daily = (
        predictions.groupby(["date", "model"], as_index=False)["prediction"].sum()
        .rename(columns={"model": "series", "prediction": "sales"})
    )
    forecast_daily["series"] = forecast_daily["series"].replace(
        {
            "lightgbm": "LightGBM",
            "holt_winters": "Holt-Winters",
            "seasonal_naive": "Seasonal naive",
        }
    )
    plot_data = pd.concat([actual_daily, forecast_daily], ignore_index=True)
    figure = px.line(
        plot_data,
        x="date",
        y="sales",
        color="series",
        markers=True,
        title="Daily portfolio sales: actual vs fixed-origin forecasts",
        template="plotly_white",
    )
    figure.update_layout(
        hovermode="x unified",
        xaxis_title="Date",
        yaxis_title="Daily total sales",
    )
    figure.write_html(destination, include_plotlyjs=True)


def _write_family_rmsle(
    comparison: pd.DataFrame,
    destination: Path,
) -> None:
    family = comparison.loc[comparison["group_type"].eq("family")]
    if family.empty:
        raise ValueError("Family-level group scores are required for visualization.")
    long = family.melt(
        id_vars="group",
        value_vars=[
            "rmsle_lightgbm",
            "rmsle_holt_winters",
            "rmsle_seasonal_naive",
        ],
        var_name="model",
        value_name="rmsle",
    )
    long["model"] = long["model"].str.removeprefix("rmsle_").replace(
        {
            "lightgbm": "LightGBM",
            "holt_winters": "Holt-Winters",
            "seasonal_naive": "Seasonal naive",
        }
    )
    figure = px.bar(
        long,
        x="group",
        y="rmsle",
        color="model",
        barmode="group",
        title="16-day validation RMSLE by product family",
        template="plotly_white",
    )
    figure.update_layout(
        xaxis_title="Product family",
        yaxis_title="RMSLE (lower is better)",
        xaxis_tickangle=-45,
    )
    figure.write_html(destination, include_plotlyjs=True)


def _write_family_examples(
    predictions: pd.DataFrame,
    comparison: pd.DataFrame,
    destination: Path,
) -> bool:
    family_comparison = comparison.loc[comparison["group_type"].eq("family")]
    selected_families: list[str] = []
    for model, difference_column in (
        ("Holt-Winters", "lightgbm_minus_holt_winters"),
        ("Seasonal naive", "lightgbm_minus_seasonal_naive"),
    ):
        winners = family_comparison.loc[
            family_comparison[difference_column].gt(0)
        ].nlargest(3, difference_column)
        selected_families.extend(winners["group"].tolist())
    selected_families = list(dict.fromkeys(selected_families))
    if not selected_families:
        return False

    actual = predictions.drop_duplicates(["date", *SERIES_KEYS])
    family_actual = (
        actual.loc[actual["family"].isin(selected_families)]
        .groupby(["date", "family"], as_index=False)["actual"]
        .sum()
        .rename(columns={"actual": "sales"})
    )
    family_actual["model"] = "Actual"
    family_forecasts = (
        predictions.loc[predictions["family"].isin(selected_families)]
        .groupby(["date", "family", "model"], as_index=False)["prediction"]
        .sum()
        .rename(columns={"prediction": "sales"})
    )
    family_forecasts["model"] = family_forecasts["model"].replace(
        {
            "lightgbm": "LightGBM",
            "holt_winters": "Holt-Winters",
            "seasonal_naive": "Seasonal naive",
        }
    )
    plot_data = pd.concat([family_actual, family_forecasts], ignore_index=True)
    figure = px.line(
        plot_data,
        x="date",
        y="sales",
        color="model",
        facet_row="family",
        markers=True,
        title="Family-level actual vs predicted sales for baseline-win examples",
        template="plotly_white",
    )
    figure.update_layout(
        height=max(500, 300 * len(selected_families)),
        hovermode="x unified",
        xaxis_title="Date",
        yaxis_title="Total family sales across stores",
    )
    figure.write_html(destination, include_plotlyjs=True)
    return True


def save_forecast_evaluation(
    predictions: pd.DataFrame,
    group_metrics: pd.DataFrame,
    output_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Save group-level comparison tables and interactive HTML visualizations."""
    frame = _validate_predictions(predictions)
    comparison = compare_group_metrics(group_metrics)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    comparison.to_csv(destination / "group_model_comparison.csv", index=False)
    better_rows: list[pd.DataFrame] = []
    for model, difference_column, score_column in (
        ("holt_winters", "lightgbm_minus_holt_winters", "rmsle_holt_winters"),
        ("seasonal_naive", "lightgbm_minus_seasonal_naive", "rmsle_seasonal_naive"),
    ):
        better = comparison.loc[comparison[difference_column].gt(0)].copy()
        better["baseline_model"] = model
        better["baseline_rmsle"] = better[score_column]
        better["rmsle_improvement_vs_lightgbm"] = better[difference_column]
        better_rows.append(
            better[
                [
                    "group_type",
                    "group",
                    "baseline_model",
                    "rmsle_lightgbm",
                    "baseline_rmsle",
                    "rmsle_improvement_vs_lightgbm",
                ]
            ]
        )
    better_groups = pd.concat(better_rows, ignore_index=True)
    better_groups.to_csv(destination / "baseline_better_groups.csv", index=False)

    wins = (
        comparison.groupby(["group_type", "best_model"], as_index=False)
        .size()
        .rename(columns={"size": "groups_won"})
    )
    wins.to_csv(destination / "group_wins_summary.csv", index=False)

    _write_daily_actual_vs_predicted(
        frame,
        destination / "actual_vs_predicted_daily.html",
    )
    _write_family_rmsle(
        comparison,
        destination / "family_rmsle_by_model.html",
    )
    has_family_examples = _write_family_examples(
        frame,
        comparison,
        destination / "family_actual_vs_predicted_examples.html",
    )
    if not has_family_examples:
        (destination / "family_actual_vs_predicted_examples.txt").write_text(
            "No family group had lower RMSLE for Holt-Winters or Seasonal naive "
            "than for LightGBM on this validation window.\n",
            encoding="utf-8",
        )
    return comparison, wins
