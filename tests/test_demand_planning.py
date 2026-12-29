"""Tests for business-facing demand-planning reliability summaries."""

import pandas as pd

from streamlit_app import _historical_model_reliability


def test_historical_model_reliability_joins_only_the_selected_model() -> None:
    origin_metrics = pd.DataFrame(
        [
            {"origin_date": "2015-05-15", "model": "lightgbm", "rmsle": 0.5},
            {"origin_date": "2015-02-15", "model": "lightgbm", "rmsle": 0.4},
            {"origin_date": "2015-02-15", "model": "seasonal_naive", "rmsle": 0.7},
        ]
    )
    portfolio_totals = pd.DataFrame(
        [
            {
                "origin_date": "2015-05-15",
                "model": "lightgbm",
                "forecast_total": 80.0,
                "actual_total": 100.0,
                "bias_percent": -20.0,
            },
            {
                "origin_date": "2015-02-15",
                "model": "lightgbm",
                "forecast_total": 95.0,
                "actual_total": 100.0,
                "bias_percent": -5.0,
            },
            {
                "origin_date": "2015-02-15",
                "model": "seasonal_naive",
                "forecast_total": 70.0,
                "actual_total": 100.0,
                "bias_percent": -30.0,
            },
        ]
    )

    reliability = _historical_model_reliability(
        origin_metrics,
        portfolio_totals,
        "lightgbm",
    )

    assert reliability["origin_date"].tolist() == ["2015-02-15", "2015-05-15"]
    assert reliability["rmsle"].tolist() == [0.4, 0.5]
    assert reliability["bias_percent"].tolist() == [-5.0, -20.0]
