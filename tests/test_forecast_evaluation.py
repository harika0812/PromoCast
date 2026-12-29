"""Tests for forecast group comparisons and evaluation visualizations."""

from __future__ import annotations

import pandas as pd
import pytest

from src.forecasting.evaluation import (
    compare_group_metrics,
    save_forecast_evaluation,
)


def _group_metrics() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"model": "lightgbm", "group_type": "family", "group": "BOOKS", "rmsle": 0.8},
            {
                "model": "holt_winters",
                "group_type": "family",
                "group": "BOOKS",
                "rmsle": 0.4,
            },
            {
                "model": "seasonal_naive",
                "group_type": "family",
                "group": "BOOKS",
                "rmsle": 0.7,
            },
        ]
    )


def _predictions() -> pd.DataFrame:
    rows = []
    for date, actual in (
        (pd.Timestamp("2020-01-01"), 10.0),
        (pd.Timestamp("2020-01-02"), 12.0),
    ):
        for model, prediction in (
            ("lightgbm", actual + 3),
            ("holt_winters", actual + 1),
            ("seasonal_naive", actual + 2),
        ):
            rows.append(
                {
                    "date": date,
                    "store_nbr": 1,
                    "family": "BOOKS",
                    "model": model,
                    "actual": actual,
                    "prediction": prediction,
                }
            )
    return pd.DataFrame(rows)


def test_group_comparison_identifies_baseline_wins() -> None:
    comparison = compare_group_metrics(_group_metrics())

    assert comparison.loc[0, "best_model"] == "holt_winters"
    assert comparison.loc[0, "lightgbm_minus_holt_winters"] == pytest.approx(0.4)
    assert comparison.loc[0, "lightgbm_minus_seasonal_naive"] == pytest.approx(0.1)


def test_evaluation_writes_comparisons_and_interactive_plots(tmp_path) -> None:
    comparison, wins = save_forecast_evaluation(
        _predictions(),
        _group_metrics(),
        tmp_path,
    )

    assert comparison["group"].tolist() == ["BOOKS"]
    assert wins.set_index("best_model")["groups_won"].to_dict() == {"holt_winters": 1}
    for filename in (
        "group_model_comparison.csv",
        "baseline_better_groups.csv",
        "group_wins_summary.csv",
        "actual_vs_predicted_daily.html",
        "family_rmsle_by_model.html",
        "family_actual_vs_predicted_examples.html",
    ):
        assert (tmp_path / filename).is_file()
        assert (tmp_path / filename).stat().st_size > 0


def test_comparison_rejects_missing_model_scores() -> None:
    metrics = _group_metrics().loc[
        _group_metrics()["model"].ne("seasonal_naive")
    ]

    with pytest.raises(ValueError, match="all three"):
        compare_group_metrics(metrics)
