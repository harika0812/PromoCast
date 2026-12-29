"""PromoCast retail intelligence for sales and demand planning."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import plotly.express as px
import psycopg2
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard.data import build_dashboard_tables  # noqa: E402
from src.data import (  # noqa: E402
    DATASET_FILES,
    DataValidationError,
    DatasetVersionError,
    list_postgres_dataset_versions,
    load_postgres_datasets,
    save_uploaded_dataset_version,
)
from src.data.preprocessing import (  # noqa: E402
    OilMissingStrategy,
    load_and_prepare,
    prepare_forecasting_data,
)
from src.database import (  # noqa: E402
    DatabaseConfigurationError,
    database_url_configured,
    dataset_uploads_enabled,
    verify_database_connection,
)
from src.data.postgres_ingestion import PostgresIngestionError  # noqa: E402
from src.forecasting.inference import (  # noqa: E402
    forecast_with_saved_models,
    load_forecast_inputs,
)

ARTIFACT_ROOT = PROJECT_ROOT / "artifacts" / "forecasting"
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PAGES = [
    "Business Overview",
    "Sales & Product Analysis",
    "Store Performance",
    "Promotion & Holiday Insights",
    "16-Day Demand Planning",
    "Sales Highlights",
    "Historical Forecast Replay",
    "Model Reliability",
]


@st.cache_data(show_spinner=False)
def _load_dashboard_data(data_dir: str) -> dict[str, Any]:
    prepared = load_and_prepare(
        data_dir,
        oil_strategy=OilMissingStrategy.KEEP_MISSING_WITH_FLAG,
    )
    return build_dashboard_tables(prepared.train, prepared.holiday_features)


@st.cache_data(show_spinner=False)
def _load_postgres_dashboard_data(version_id: str) -> dict[str, Any]:
    prepared = prepare_forecasting_data(
        load_postgres_datasets(version_id),
        oil_strategy=OilMissingStrategy.KEEP_MISSING_WITH_FLAG,
    )
    return build_dashboard_tables(prepared.train, prepared.holiday_features)


@st.cache_data(show_spinner=False)
def _load_forecasts(
    artifact_root: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    root = Path(artifact_root)
    forecast = pd.read_csv(root / "future_forecasts.csv", parse_dates=["date"])
    metadata = json.loads((root / "run_metadata.json").read_text(encoding="utf-8"))
    return forecast, metadata


@st.cache_data(show_spinner=False)
def _load_latest_historical_replay(
    replay_root: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]] | None:
    root = Path(replay_root)
    replay_metadata_paths = sorted(
        root.glob("run_*/replay_metadata.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not replay_metadata_paths:
        return None
    run_dir = replay_metadata_paths[0].parent
    predictions = pd.read_csv(run_dir / "validation_predictions.csv", parse_dates=["date"])
    metrics = pd.read_csv(run_dir / "model_metrics.csv")
    metadata = json.loads(replay_metadata_paths[0].read_text(encoding="utf-8"))
    return predictions, metrics, metadata


@st.cache_data(show_spinner=False)
def _load_latest_multi_origin_results(
    results_root: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]] | None:
    root = Path(results_root)
    metadata_paths = sorted(
        root.glob("run_*/run_metadata.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not metadata_paths:
        return None
    run_dir = metadata_paths[0].parent
    summary = pd.read_csv(run_dir / "model_performance_summary.csv")
    origin_metrics = pd.read_csv(run_dir / "origin_model_metrics.csv")
    portfolio_totals = pd.read_csv(run_dir / "portfolio_totals.csv")
    largest_errors = pd.read_csv(run_dir / "largest_errors_by_origin_model.csv")
    metadata = json.loads(metadata_paths[0].read_text(encoding="utf-8"))
    return summary, origin_metrics, portfolio_totals, largest_errors, metadata


def _period(
    frame: pd.DataFrame,
    column: str,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    mask = frame[column].dt.date.between(start_date, end_date)
    return frame.loc[mask]


def _money(value: float) -> str:
    return f"${value:,.2f}"


def _compact_money(value: float) -> str:
    if abs(value) >= 1_000_000_000:
        return f"${value / 1_000_000_000:,.2f}B"
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:,.1f}M"
    if abs(value) >= 1_000:
        return f"${value / 1_000:,.1f}K"
    return _money(value)


def _bar_chart(
    frame: pd.DataFrame,
    *,
    x: str,
    y: str,
    title: str,
    y_title: str,
    color: str | None = None,
    horizontal: bool = False,
) -> None:
    if frame.empty:
        st.info("No records match these filters.")
        return
    figure = px.bar(
        frame,
        x=y if horizontal else x,
        y=x if horizontal else y,
        color=color,
        orientation="h" if horizontal else "v",
        title=title,
        template="plotly_white",
        labels={x: x.replace("_", " ").title(), y: y_title},
    )
    figure.update_layout(
        margin=dict(l=12, r=12, t=54, b=12),
        yaxis_title=y_title if not horizontal else "",
        xaxis_title="" if not horizontal else y_title,
    )
    st.plotly_chart(figure, width="stretch")


def _line_chart(
    frame: pd.DataFrame,
    *,
    x: str,
    y: str,
    title: str,
    y_title: str,
    color: str | None = None,
) -> None:
    if frame.empty:
        st.info("No records match these filters.")
        return
    figure = px.line(
        frame,
        x=x,
        y=y,
        color=color,
        markers=False,
        title=title,
        template="plotly_white",
    )
    figure.update_layout(
        hovermode="x unified",
        margin=dict(l=12, r=12, t=54, b=12),
        xaxis_title="Date",
        yaxis_title=y_title,
    )
    st.plotly_chart(figure, width="stretch")


def _store_name(store_nbr: int, store_daily: pd.DataFrame) -> str:
    rows = store_daily.loc[store_daily["store_nbr"].eq(store_nbr)]
    if rows.empty:
        return f"Store {store_nbr}"
    return f"Store {store_nbr} · {rows.iloc[0]['city']}"


def _render_overview_forecast(
    tables: dict[str, Any],
    forecast: pd.DataFrame,
    metadata: dict[str, Any],
    stores: pd.DataFrame,
    top_store: pd.Series,
    top_family: pd.Series,
) -> None:
    st.subheader("Sales estimate for the 16-day period")
    forecast_controls = st.columns(2)
    store_options = sorted(stores["store_nbr"].astype(int).unique().tolist())
    default_store = int(top_store["store_nbr"])
    selected_store = forecast_controls[0].selectbox(
        "Store",
        store_options,
        index=store_options.index(default_store),
        format_func=lambda number: _store_name(number, stores),
        key="overview_forecast_store",
    )
    family_options = sorted(forecast["family"].dropna().unique().tolist())
    default_family = str(top_family["family"])
    selected_family = forecast_controls[1].selectbox(
        "Product family",
        family_options,
        index=family_options.index(default_family),
        format_func=lambda family: family.title(),
        key="overview_forecast_family",
    )
    selected_history = tables["planning_history"].loc[
        tables["planning_history"]["store_nbr"].eq(selected_store)
        & tables["planning_history"]["family"].eq(selected_family)
    ]
    history_daily = selected_history.groupby("date", as_index=False)[
        "actual_sales"
    ].sum()
    history_daily = history_daily.rename(columns={"actual_sales": "sales"})
    history_daily["series"] = "Recorded sales"
    selected_predictions = forecast.loc[
        forecast["store_nbr"].eq(selected_store)
        & forecast["family"].eq(selected_family)
        & forecast["model"].eq(metadata["best_model_by_validation_rmsle"])
    ]
    prediction_daily = (
        selected_predictions.groupby("date", as_index=False)["prediction"]
        .sum()
        .rename(columns={"prediction": "sales"})
    )
    prediction_daily["series"] = "Estimated sales"
    forecast_chart_data = pd.concat(
        [
            history_daily.loc[:, ["date", "sales", "series"]],
            prediction_daily.loc[:, ["date", "sales", "series"]],
        ],
        ignore_index=True,
    )
    forecast_figure = px.line(
        forecast_chart_data,
        x="date",
        y="sales",
        color="series",
        template="plotly_white",
    )
    for trace in forecast_figure.data:
        if trace.name != "Recorded sales":
            trace.line.dash = "dash"
    forecast_figure.update_layout(
        hovermode="x unified",
        margin=dict(l=12, r=12, t=10, b=12),
        xaxis_title="Date",
        yaxis_title="Sales (USD)",
        legend_title="",
    )
    st.plotly_chart(forecast_figure, width="stretch")
    st.caption(
        f"Recorded sales end {metadata['train_end']}. The dashed line estimates "
        f"sales for {metadata['test_start']}–{metadata['test_end']}; those values "
        "are not observed sales."
    )


def _render_business_overview(
    tables: dict[str, Any],
    start_date: date,
    end_date: date,
    forecast: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    daily = _period(tables["daily_sales"], "date", start_date, end_date)
    stores = _period(tables["store_daily"], "date", start_date, end_date)
    families = _period(tables["family_daily"], "date", start_date, end_date)
    if daily.empty:
        st.warning("No sales records are available in this date range.")
        return

    store_totals = stores.groupby("store_nbr", as_index=False)["daily_sales"].sum()
    family_totals = families.groupby("family", as_index=False)["family_sales"].sum()
    top_store = store_totals.sort_values("daily_sales", ascending=False).iloc[0]
    top_family = family_totals.sort_values("family_sales", ascending=False).iloc[0]
    total_sales = float(daily["total_sales"].sum())
    family_sales = float(top_family["family_sales"])
    family_share = family_sales / total_sales if total_sales else 0.0

    metrics = st.columns(4)
    metrics[0].metric(
        "Sales total",
        _compact_money(total_sales),
        help=(
            f"Exact observed sales: {_money(total_sales)} "
            f"({start_date} through {end_date})."
        ),
    )
    metrics[1].metric(
        "Top family",
        str(top_family["family"]).title(),
        f"{family_share:.1%} share",
        delta_color="off",
        help=f"Source family: {top_family['family']}. Sales: {_money(family_sales)}.",
    )
    metrics[2].metric(
        "Top store",
        f"Store {int(top_store['store_nbr'])}",
        f"{_compact_money(float(top_store['daily_sales']))} sales",
        delta_color="off",
        help=(
            f"{_store_name(int(top_store['store_nbr']), stores)} · "
            f"{_money(float(top_store['daily_sales']))} sales."
        ),
    )
    metrics[3].metric(
        "Estimate period",
        f"{metadata['horizon_days']} days",
        "Past dates",
        delta_color="off",
        help=f"Forecast dates: {metadata['test_start']} through {metadata['test_end']}.",
    )

    trend_column, insight_column = st.columns([1.55, 1])
    with trend_column, st.container(border=True):
        trend_controls = st.columns([1, 1.5])
        trend_controls[0].subheader("Sales trend")
        resolution = trend_controls[1].segmented_control(
            "Trend interval",
            ["Monthly", "Weekly", "Daily"],
            label_visibility="collapsed",
            key="overview_trend_interval",
            default="Monthly",
        )
        if resolution == "Monthly":
            trend = daily.assign(
                period=daily["date"].dt.to_period("M").dt.to_timestamp()
            )
        elif resolution == "Weekly":
            trend = daily.assign(
                period=daily["date"].dt.to_period("W-SUN").dt.start_time
            )
        else:
            trend = daily.assign(period=daily["date"])
        trend = trend.groupby("period", as_index=False)["total_sales"].sum()
        _line_chart(
            trend,
            x="period",
            y="total_sales",
            title=f"{resolution} sales",
            y_title="Sales (USD)",
        )

    daily_weekday = daily.assign(weekday=daily["date"].dt.day_name()).groupby(
        "weekday", as_index=False
    )["total_sales"].mean()
    high_day = daily_weekday.sort_values("total_sales", ascending=False).iloc[0]
    low_day = daily_weekday.sort_values("total_sales", ascending=True).iloc[0]
    with insight_column, st.container(border=True):
        st.subheader("Key insights")
        st.markdown(
            f"**{str(top_family['family']).title()}** contributed "
            f"**{family_share:.1%}** of "
            "sales in the selected period."
        )
        st.markdown(
            f"**{_store_name(int(top_store['store_nbr']), stores)}** led observed "
            f"sales at **{_money(float(top_store['daily_sales']))}**."
        )
        st.markdown(
            f"Average daily sales were highest on **{high_day['weekday']}** and "
            f"lowest on **{low_day['weekday']}**."
        )
        st.caption(
            "These summaries show what happened in the selected dates; they do "
            "not explain what caused sales to change."
        )

    family_column, store_column, promotion_column = st.columns(3)
    with family_column, st.container(border=True):
        st.subheader("Sales by product family")
        ranked_families = family_totals.sort_values(
            "family_sales",
            ascending=False,
        )
        pie_data = ranked_families.head(5).rename(
            columns={"family": "product_family", "family_sales": "sales"}
        )
        pie_data["product_family"] = pie_data["product_family"].str.title()
        remaining_sales = float(ranked_families["family_sales"].sum()) - float(
            pie_data["sales"].sum()
        )
        if remaining_sales > 0:
            pie_data = pd.concat(
                [
                    pie_data,
                    pd.DataFrame(
                        [{"product_family": "Other families", "sales": remaining_sales}]
                    ),
                ],
                ignore_index=True,
            )
        pie = px.pie(
            pie_data,
            names="product_family",
            values="sales",
            hole=0.62,
            color_discrete_sequence=[
                "#6547d5",
                "#4388e8",
                "#31aa8b",
                "#ed9a36",
                "#9696a8",
                "#d9d4ed",
            ],
            template="plotly_white",
        )
        pie.update_traces(textposition="inside", textinfo="percent")
        pie.update_layout(
            showlegend=True,
            legend_title_text="",
            margin=dict(l=4, r=4, t=8, b=8),
            annotations=[
                {
                    "text": f"{_money(total_sales)}<br>Total sales",
                    "x": 0.5,
                    "y": 0.5,
                    "showarrow": False,
                    "font": {"size": 12},
                }
            ],
        )
        st.plotly_chart(pie, width="stretch")

    with store_column, st.container(border=True):
        st.subheader("Store performance")
        store_chart = (
            stores.groupby("store_nbr", as_index=False)["daily_sales"]
            .sum()
            .nlargest(5, "daily_sales")
        )
        store_chart["store_label"] = store_chart["store_nbr"].map(
            lambda number: _store_name(int(number), stores)
        )
        _bar_chart(
            store_chart,
            x="store_label",
            y="daily_sales",
            title="Top stores by sales",
            y_title="Sales (USD)",
            horizontal=True,
        )

    with promotion_column, st.container(border=True):
        st.subheader("Promotion comparison")
        promotion = _period(
            tables["promotion_daily"],
            "date",
            start_date,
            end_date,
        )
        promotion = (
            promotion.groupby("promotion_status", as_index=False)
            .agg(
                total_sales=("total_sales", "sum"),
                sales_observations=("sales_observations", "sum"),
            )
        )
        promotion["average_sales_per_observation"] = (
            promotion["total_sales"] / promotion["sales_observations"]
        )
        promotion = promotion.loc[
            promotion["promotion_status"].isin(["promoted", "not_promoted"])
        ]
        promotion["promotion_status"] = promotion["promotion_status"].map(
            {
                "not_promoted": "No promotion listed",
                "promoted": "Promotion listed",
            }
        )
        _bar_chart(
            promotion,
            x="promotion_status",
            y="average_sales_per_observation",
            title="Average daily sales per store and family",
            y_title="Average sales (USD)",
            color="promotion_status",
        )
        st.caption(
            "The promotion file marks promotion activity. This comparison does "
            "not show that promotions caused sales to change."
        )

    forecast_column, recommendation_column = st.columns([1.7, 1])
    with forecast_column, st.container(border=True):
        if tables["summary"]["training_end"] != metadata["train_end"]:
            st.warning(
                "The estimate ends on a different date from the sales shown. "
                "Refresh the estimate before comparing the figures."
            )
        else:
            _render_overview_forecast(
                tables,
                forecast,
                metadata,
                stores,
                top_store,
                top_family,
            )

    with recommendation_column, st.container(border=True):
        st.subheader("Sales highlights")
        st.markdown(
            f"**{top_family['family']}** was the highest-selling family, with "
            f"{family_share:.1%} of sales in this period."
        )
        st.markdown(
            f"**{_store_name(int(top_store['store_nbr']), stores)}** had the "
            f"highest store sales: {_money(float(top_store['daily_sales']))}."
        )
        st.caption(
            "These figures describe the selected dates; they do not explain why "
            "sales differed."
        )


def _render_sales_products(
    tables: dict[str, Any],
    start_date: date,
    end_date: date,
) -> None:
    families = _period(tables["family_daily"], "date", start_date, end_date)
    if families.empty:
        st.warning("No product-family sales are available in this date range.")
        return

    totals = (
        families.groupby("family", as_index=False)["family_sales"]
        .sum()
        .sort_values("family_sales", ascending=False)
    )
    family_options = totals["family"].tolist()
    default_families = family_options[: min(5, len(family_options))]
    selected_families = st.multiselect(
        "Product families to compare",
        family_options,
        default=default_families,
        format_func=lambda family: family.title(),
    )
    selected_totals = totals.loc[totals["family"].isin(selected_families)].copy()
    selected_totals["family_label"] = selected_totals["family"].str.title()
    period_sales = float(families["family_sales"].sum())
    selected_totals["share_of_period_sales"] = (
        selected_totals["family_sales"] / period_sales
    )

    left, right = st.columns(2)
    with left:
        _bar_chart(
            selected_totals.sort_values("family_sales", ascending=False),
            x="family_label",
            y="family_sales",
            title="Selected family sales",
            y_title="Sales (USD)",
            horizontal=True,
        )
    with right:
        trend = families.loc[
            families["family"].isin(selected_families)
        ].copy()
        trend["family_label"] = trend["family"].str.title()
        _line_chart(
            trend,
            x="date",
            y="family_sales",
            title="Daily sales by product family",
            y_title="Sales (USD)",
            color="family_label",
        )

    if not selected_totals.empty:
        family_display = selected_totals.loc[
            :,
            ["family_label", "family_sales", "share_of_period_sales"],
        ].rename(
            columns={
                "family_label": "Product family",
                "family_sales": "Sales (USD)",
                "share_of_period_sales": "Share of period sales",
            }
        )
        st.dataframe(
            family_display.style.format(
                {
                    "Sales (USD)": "${:,.2f}",
                    "Share of period sales": "{:.1%}",
                }
            ),
            hide_index=True,
            width="stretch",
        )


def _render_store_performance(
    tables: dict[str, Any],
    start_date: date,
    end_date: date,
) -> None:
    stores = _period(tables["store_daily"], "date", start_date, end_date)
    if stores.empty:
        st.warning("No store sales are available in this date range.")
        return

    filter_columns = st.columns(2)
    cities = sorted(stores["city"].dropna().unique().tolist())
    store_types = sorted(stores["store_type"].dropna().unique().tolist())
    with filter_columns[0]:
        selected_cities = st.multiselect("City", cities)
    with filter_columns[1]:
        selected_types = st.multiselect("Store format", store_types)
    if selected_cities:
        stores = stores.loc[stores["city"].isin(selected_cities)]
    if selected_types:
        stores = stores.loc[stores["store_type"].isin(selected_types)]
    if stores.empty:
        st.warning("No stores match the selected city and format.")
        return

    summary = (
        stores.groupby(
            ["store_nbr", "city", "state", "store_type"],
            as_index=False,
        )
        .agg(
            total_sales=("daily_sales", "sum"),
            average_daily_sales=("daily_sales", "mean"),
            sales_days=("date", "nunique"),
            highest_daily_sales=("daily_sales", "max"),
            lowest_daily_sales=("daily_sales", "min"),
        )
    )
    top_store = summary.sort_values("total_sales", ascending=False).iloc[0]

    metric_columns = st.columns(3)
    metric_columns[0].metric("Stores shown", f"{summary['store_nbr'].nunique():,}")
    metric_columns[1].metric("Top store", f"Store {int(top_store['store_nbr'])}")
    metric_columns[2].metric(
        "Sales for top store",
        _money(float(top_store["total_sales"])),
    )

    _bar_chart(
        summary.nlargest(15, "total_sales"),
        x="store_nbr",
        y="total_sales",
        title="Store sales ranking",
        y_title="Sales (USD)",
        horizontal=True,
    )
    options = sorted(summary["store_nbr"].astype(int).unique().tolist())
    selected_store = st.selectbox(
        "View a store's sales trend",
        options,
        format_func=lambda value: _store_name(value, stores),
    )
    trend = stores.loc[stores["store_nbr"].eq(selected_store)]
    _line_chart(
        trend,
        x="date",
        y="daily_sales",
        title=f"{_store_name(selected_store, stores)} · daily sales",
        y_title="Sales (USD)",
    )
    st.caption(
        "Daily high, low, and average values summarize the selected dates. "
        "They do not explain why stores differ."
    )
    display = summary.sort_values("total_sales", ascending=False).rename(
        columns={
            "store_nbr": "Store",
            "city": "City",
            "state": "State",
            "store_type": "Format",
            "total_sales": "Sales (USD)",
            "average_daily_sales": "Average daily sales (USD)",
            "sales_days": "Days with sales records",
            "highest_daily_sales": "Highest daily sales (USD)",
            "lowest_daily_sales": "Lowest daily sales (USD)",
        }
    )
    st.dataframe(
        display.style.format(
            {
                "Sales (USD)": "${:,.2f}",
                "Average daily sales (USD)": "${:,.2f}",
                "Highest daily sales (USD)": "${:,.2f}",
                "Lowest daily sales (USD)": "${:,.2f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )


def _render_promotion_holidays(
    tables: dict[str, Any],
    start_date: date,
    end_date: date,
) -> None:
    promotion = _period(tables["promotion_daily"], "date", start_date, end_date)
    if promotion.empty:
        st.warning("No promotion-related sales records are available in this date range.")
        return
    families = sorted(promotion["family"].unique().tolist())
    selected_families = st.multiselect(
        "Product families",
        families,
        default=families,
        format_func=lambda family: family.title(),
        key="promotion_families",
    )
    promotion = promotion.loc[promotion["family"].isin(selected_families)]
    promotion_summary = (
        promotion.groupby("promotion_status", as_index=False)
        .agg(
            total_sales=("total_sales", "sum"),
            sales_observations=("sales_observations", "sum"),
        )
    )
    promotion_summary["average_sales_per_observation"] = (
        promotion_summary["total_sales"] / promotion_summary["sales_observations"]
    )
    status_order = ["not_promoted", "promoted", "unknown"]
    promotion_summary["promotion_status"] = pd.Categorical(
        promotion_summary["promotion_status"],
        categories=status_order,
        ordered=True,
    )
    promotion_summary = promotion_summary.sort_values("promotion_status")
    promotion_summary["promotion_label"] = promotion_summary[
        "promotion_status"
    ].map(
        {
            "not_promoted": "No promotion listed",
            "promoted": "Promotion listed",
            "unknown": "Not recorded",
        }
    )

    st.subheader("Sales with and without promotion records")
    _bar_chart(
        promotion_summary,
        x="promotion_label",
        y="average_sales_per_observation",
        title="Average daily sales per store and product family",
        y_title="Average sales (USD)",
    )
    st.caption(
        "These groups can contain different dates, stores and product families. "
        "The comparison does not show that promotions caused the difference."
    )
    promotion_display = (
        promotion_summary.drop(columns="promotion_status")
        .rename(
            columns={
                "promotion_label": "Promotion status",
                "total_sales": "Sales (USD)",
                "sales_observations": "Number of records",
                "average_sales_per_observation": "Average per store and family (USD)",
            }
        )
    )
    st.dataframe(
        promotion_display.style.format(
            {
                "Sales (USD)": "${:,.2f}",
                "Average per store and family (USD)": "${:,.2f}",
                "Number of records": "{:,.0f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Sales on dates with holiday records")
    holiday = _period(tables["holiday_daily"], "date", start_date, end_date)
    holiday_summary = (
        holiday.groupby("mapped_event_status", as_index=False)
        .agg(
            total_store_sales=("daily_sales", "sum"),
            store_days=("daily_sales", "size"),
        )
    )
    holiday_summary["average_store_sales"] = (
        holiday_summary["total_store_sales"] / holiday_summary["store_days"]
    )
    holiday_labels = {
        "no mapped event": "No holiday listed",
        "non-transferred only": "Holiday listed",
        "transferred only": "Transferred holiday listed",
        "both statuses": "Holiday and transferred holiday listed",
    }
    holiday_summary["holiday_label"] = holiday_summary[
        "mapped_event_status"
    ].map(holiday_labels)
    _bar_chart(
        holiday_summary.sort_values("average_store_sales", ascending=False),
        x="holiday_label",
        y="average_store_sales",
        title="Average daily store sales by holiday listing",
        y_title="Average store sales (USD)",
    )
    st.caption(
        "The holiday file lists events for dates and locations; it does not "
        "confirm whether an event was observed in a store."
    )
    st.dataframe(
        holiday_summary.drop(columns="mapped_event_status").rename(
            columns={
                "holiday_label": "Holiday record",
                "total_store_sales": "Store sales (USD)",
                "store_days": "Number of store dates",
                "average_store_sales": "Average store sales (USD)",
            }
        ).style.format(
            {
                "Store sales (USD)": "${:,.2f}",
                "Average store sales (USD)": "${:,.2f}",
                "Number of store dates": "{:,.0f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )


def _filter_forecast_scope(
    frame: pd.DataFrame,
    store_selection: int | str,
    family_selection: str,
) -> pd.DataFrame:
    selected = frame
    if store_selection != "All stores":
        selected = selected.loc[selected["store_nbr"].eq(store_selection)]
    if family_selection != "All families":
        selected = selected.loc[selected["family"].eq(family_selection)]
    return selected


def _historical_model_reliability(
    origin_metrics: pd.DataFrame,
    portfolio_totals: pd.DataFrame,
    model: str,
) -> pd.DataFrame:
    model_metrics = origin_metrics.loc[
        origin_metrics["model"].eq(model),
        ["origin_date", "model", "rmsle"],
    ]
    model_totals = portfolio_totals.loc[
        portfolio_totals["model"].eq(model),
        ["origin_date", "model", "forecast_total", "actual_total", "bias_percent"],
    ]
    if model_metrics.empty or model_totals.empty:
        return pd.DataFrame()
    return (
        model_metrics.merge(
            model_totals,
            on=["origin_date", "model"],
            how="inner",
            validate="one_to_one",
        )
        .sort_values("origin_date")
        .reset_index(drop=True)
    )


def _render_demand_model_reliability(model: str) -> None:
    st.subheader("What past tests say about this estimate")
    saved_results = _load_latest_multi_origin_results(
        str(ARTIFACT_ROOT / "multi_origin")
    )
    if saved_results is None:
        st.info(
            "Multi-period test results are not available. This is a point "
            "estimate; PromoCast has not calculated a reliable prediction range."
        )
        return

    _, origin_metrics, portfolio_totals, _, run_metadata = saved_results
    reliability = _historical_model_reliability(
        origin_metrics,
        portfolio_totals,
        model,
    )
    if reliability.empty:
        st.info(
            f"No multi-period test results are available for {model}. "
            "This is a point estimate; no reliable prediction range is available."
        )
        return

    window_count = len(reliability)
    horizon_days = run_metadata.get("horizon_days")
    horizon_label = (
        f"{horizon_days}-day " if isinstance(horizon_days, int) else ""
    )
    average_rmsle = float(reliability["rmsle"].mean())
    metric_columns = st.columns(2)
    metric_columns[0].metric(
        "Historical test windows",
        str(window_count),
    )
    metric_columns[1].metric(
        "Average backtest RMSLE",
        f"{average_rmsle:.3f}",
        help="A historical error score; lower is better. It is not a percentage or a confidence range.",
    )

    bias = reliability["bias_percent"].astype(float)
    underforecast = bias.loc[bias.lt(0)]
    if not underforecast.empty:
        shortfalls = -underforecast
        st.warning(
            f"In {len(underforecast)} of {window_count} past {horizon_label}tests, "
            "the model's total sales estimate was below actual sales. The "
            f"shortfall in those periods ranged from {shortfalls.min():.1f}% "
            f"to {shortfalls.max():.1f}% of actual sales."
        )
    else:
        st.info(
            f"The model did not underforecast total sales in these "
            f"{window_count} past {horizon_label}tests."
        )
    st.caption(
        "These are portfolio-level historical results, not a prediction range "
        "for the selected store or product family. Daily values are point "
        "estimates; no calibrated confidence interval is available, and no "
        "blanket adjustment has been applied."
    )

    with st.expander("View past portfolio results"):
        result_table = reliability.loc[
            :,
            [
                "origin_date",
                "forecast_total",
                "actual_total",
                "bias_percent",
                "rmsle",
            ],
        ].rename(
            columns={
                "origin_date": "Forecast origin",
                "forecast_total": "Forecast sales (USD)",
                "actual_total": "Actual sales (USD)",
                "bias_percent": "Difference vs actual",
                "rmsle": "RMSLE",
            }
        )
        st.dataframe(
            result_table.style.format(
                {
                    "Forecast sales (USD)": "${:,.0f}",
                    "Actual sales (USD)": "${:,.0f}",
                    "Difference vs actual": "{:+.1f}%",
                    "RMSLE": "{:.3f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )


def _render_demand_planning(
    tables: dict[str, Any],
    forecast: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    if tables["summary"]["training_end"] != metadata["train_end"]:
        st.error(
            "The sales files and saved estimate use different end dates. "
            "Refresh the estimate before comparing it with recorded sales."
        )
        return

    forecast_model = metadata.get("best_model_by_validation_rmsle")
    if not forecast_model or forecast_model not in forecast["model"].unique():
        st.error("A matching sales estimate is not available.")
        return

    st.info(
        f"Recorded sales in the files end on {metadata['train_end']}. The "
        f"estimate shown is for {metadata['test_start']}–{metadata['test_end']}, "
        "a past period in the downloaded files. Sales for those dates are not "
        "included, so the estimate is not an observed result."
    )
    _render_demand_model_reliability(forecast_model)
    stores = sorted(forecast["store_nbr"].dropna().unique().tolist())
    families = sorted(forecast["family"].dropna().unique().tolist())
    controls = st.columns(2)
    with controls[0]:
        store_selection = st.selectbox("Store", ["All stores", *stores])
    with controls[1]:
        family_selection = st.selectbox("Product family", ["All families", *families])

    forecast_dates = pd.DatetimeIndex(forecast["date"].drop_duplicates().sort_values())
    min_date, max_date = forecast_dates.min().date(), forecast_dates.max().date()
    selected_dates = st.date_input(
        "Estimate dates",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:
        start_date, end_date = selected_dates
    elif isinstance(selected_dates, date):
        start_date = end_date = selected_dates
    else:
        start_date, end_date = min_date, max_date

    scoped_forecast = _filter_forecast_scope(
        forecast,
        store_selection,
        family_selection,
    )
    scoped_forecast = scoped_forecast.loc[
        scoped_forecast["date"].dt.date.between(start_date, end_date)
        & scoped_forecast["model"].eq(forecast_model)
    ]
    history = _filter_forecast_scope(
        tables["planning_history"],
        store_selection,
        family_selection,
    )
    historical_daily = history.groupby("date", as_index=False)["actual_sales"].sum()
    if scoped_forecast.empty:
        st.warning("No estimated sales match these selections.")
        return

    if historical_daily.empty:
        st.warning("No recorded sales match these store and family selections.")
        return
    historical_daily = historical_daily.rename(columns={"actual_sales": "sales"})
    historical_daily["series"] = "Recorded sales"
    predicted_daily = (
        scoped_forecast.groupby("date", as_index=False)["prediction"]
        .sum()
        .rename(columns={"prediction": "sales"})
    )
    predicted_daily["series"] = "Estimated sales"
    chart_data = pd.concat(
        [
            historical_daily.loc[:, ["date", "sales", "series"]],
            predicted_daily.loc[:, ["date", "sales", "series"]],
        ],
        ignore_index=True,
    )
    _line_chart(
        chart_data,
        x="date",
        y="sales",
        title="Recorded sales and sales estimate",
        y_title="Sales (USD)",
        color="series",
    )

    estimate_total = float(scoped_forecast["prediction"].sum())
    columns = st.columns(3)
    columns[0].metric(
        "Recorded sales in history",
        _money(float(historical_daily["sales"].sum())),
    )
    columns[1].metric(
        "Estimated sales",
        _money(estimate_total),
    )
    columns[2].metric(
        "Estimate dates",
        f"{scoped_forecast['date'].nunique()} days",
    )
    st.caption(
        f"Recorded sales shown from {historical_daily['date'].min().date()} "
        f"through {historical_daily['date'].max().date()}."
    )
    estimate_table = (
        predicted_daily.rename(
            columns={"date": "Date", "sales": "Estimated sales (USD)"}
        )
        .drop(columns="series")
        .sort_values("Date")
    )
    st.dataframe(
        estimate_table.style.format({"Estimated sales (USD)": "${:,.2f}"}),
        hide_index=True,
        width="stretch",
    )


def _render_sales_highlights(
    tables: dict[str, Any],
    start_date: date,
    end_date: date,
) -> None:
    stores = _period(tables["store_daily"], "date", start_date, end_date)
    families = _period(tables["family_daily"], "date", start_date, end_date)
    promotion = _period(tables["promotion_daily"], "date", start_date, end_date)
    daily = _period(tables["daily_sales"], "date", start_date, end_date)
    if daily.empty or stores.empty or families.empty:
        st.warning("No sales observations are available in this date range.")
        return

    top_store = (
        stores.groupby("store_nbr", as_index=False)["daily_sales"]
        .sum()
        .sort_values("daily_sales", ascending=False)
        .iloc[0]
    )
    top_family = (
        families.groupby("family", as_index=False)["family_sales"]
        .sum()
        .sort_values("family_sales", ascending=False)
        .iloc[0]
    )
    period_total = float(daily["total_sales"].sum())
    family_share = (
        float(top_family["family_sales"]) / period_total if period_total else 0.0
    )
    weekday = daily.assign(
        day_number=daily["date"].dt.dayofweek,
        day_name=daily["date"].dt.day_name(),
    )
    weekday_summary = (
        weekday.groupby(["day_number", "day_name"], as_index=False)
        .agg(
            average_daily_sales=("total_sales", "mean"),
            dates=("date", "nunique"),
        )
        .sort_values("day_number")
        .rename(
            columns={
                "day_name": "Day",
                "average_daily_sales": "Average sales (USD)",
                "dates": "Number of dates",
            }
        )
    )
    promotion_summary = (
        promotion.groupby("promotion_status", as_index=False)
        .agg(
            total_sales=("total_sales", "sum"),
            records=("sales_observations", "sum"),
        )
    )
    promotion_summary["average_sales"] = (
        promotion_summary["total_sales"] / promotion_summary["records"]
    )
    promotion_summary["Promotion status"] = promotion_summary[
        "promotion_status"
    ].map(
        {
            "not_promoted": "No promotion listed",
            "promoted": "Promotion listed",
            "unknown": "Not recorded",
        }
    )

    st.subheader("Sales summary for the selected dates")
    metrics = st.columns(4)
    metrics[0].metric("Total sales", _compact_money(period_total))
    metrics[1].metric("Sales days", f"{daily['date'].nunique():,}")
    metrics[2].metric("Stores", f"{stores['store_nbr'].nunique():,}")
    metrics[3].metric("Product families", f"{families['family'].nunique():,}")
    st.markdown(
        f"**Top family:** {str(top_family['family']).title()} — "
        f"{_money(float(top_family['family_sales']))} "
        f"({family_share:.1%} of sales)."
    )
    st.markdown(
        f"**Top store:** {_store_name(int(top_store['store_nbr']), stores)} — "
        f"{_money(float(top_store['daily_sales']))}."
    )
    st.subheader("Average sales by day of week")
    st.dataframe(
        weekday_summary.drop(columns="day_number").style.format(
            {"Average sales (USD)": "${:,.2f}", "Number of dates": "{:,.0f}"}
        ),
        hide_index=True,
        width="stretch",
    )
    st.subheader("Sales by promotion status")
    st.dataframe(
        promotion_summary.loc[
            :,
            ["Promotion status", "total_sales", "records", "average_sales"],
        ]
        .rename(
            columns={
                "total_sales": "Sales (USD)",
                "records": "Number of records",
                "average_sales": "Average per store and family (USD)",
            }
        )
        .style.format(
            {
                "Sales (USD)": "${:,.2f}",
                "Number of records": "{:,.0f}",
                "Average per store and family (USD)": "${:,.2f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "All figures summarize the selected dates. Promotion records do not "
        "show that a promotion caused a sales change."
    )


def _render_historical_replay() -> None:
    replay_root = ARTIFACT_ROOT / "historical_replay"
    replay = _load_latest_historical_replay(str(replay_root))
    st.caption(
        "Historical simulation: the forecast uses only data available through "
        "the selected origin; later observed sales are used only to score it."
    )
    if replay is None:
        st.info(
            "No replay results yet. From the project root, run "
            "`python scripts\\run_historical_replay.py`."
        )
        return

    predictions, metrics, metadata = replay
    st.caption(
        f"Origin: {metadata['forecast_origin']} · Evaluation: "
        f"{metadata['forecast_start']}–{metadata['forecast_end']} · "
        f"{metadata['horizon_days']} days · Historical Kaggle data, not live."
    )
    metric_columns = st.columns(3)
    metric_order = ("lightgbm", "holt_winters", "seasonal_naive")
    metric_labels = {
        "lightgbm": "LightGBM RMSLE",
        "holt_winters": "Holt-Winters RMSLE",
        "seasonal_naive": "Seasonal naive RMSLE",
    }
    for column, model_name in zip(metric_columns, metric_order):
        metric_row = metrics.loc[metrics["model"].eq(model_name)]
        if not metric_row.empty:
            column.metric(
                metric_labels[model_name],
                f"{float(metric_row.iloc[0]['rmsle']):.4f}",
            )

    actual = predictions.drop_duplicates(["date", "store_nbr", "family"])
    actual_daily = (
        actual.groupby("date", as_index=False)["actual"]
        .sum()
        .rename(columns={"actual": "sales"})
    )
    actual_daily["series"] = "Actual (observed later)"
    model_daily = (
        predictions.groupby(["date", "model"], as_index=False)["prediction"]
        .sum()
        .rename(columns={"model": "series", "prediction": "sales"})
    )
    model_daily["series"] = model_daily["series"].replace(
        {
            "lightgbm": "LightGBM",
            "holt_winters": "Holt-Winters",
            "seasonal_naive": "Seasonal naive",
        }
    )
    chart = px.line(
        pd.concat([actual_daily, model_daily], ignore_index=True),
        x="date",
        y="sales",
        color="series",
        markers=True,
        template="plotly_white",
        title="Historical replay: predicted and later-observed daily sales",
    )
    chart.update_layout(
        hovermode="x unified",
        xaxis_title="Date",
        yaxis_title="Sales (USD)",
        legend_title="",
    )
    st.plotly_chart(chart, width="stretch")
    st.dataframe(metrics, hide_index=True, width="stretch")
    st.caption(
        "This is a historical replay, not a live forecast. Promotions and "
        "mapped holiday records from the held-out dates are assumed to have "
        "been known at the simulated origin."
    )


def _render_model_reliability() -> None:
    result = _load_latest_multi_origin_results(
        str(ARTIFACT_ROOT / "multi_origin")
    )
    st.caption(
        "Compare model errors and total-sales bias across separate historical "
        "forecast origins. These backtests use historical data, not live sales."
    )
    if result is None:
        st.info(
            "No multi-origin results yet. From the project root, run "
            "`python scripts\\run_multi_origin_backtest.py`."
        )
        return

    summary, origin_metrics, portfolio_totals, largest_errors, metadata = result
    st.caption(
        f"{len(metadata['origin_dates'])} origins · "
        f"{metadata['horizon_days']}-day horizon · "
        f"LightGBM rounds: {metadata['lgbm_estimators']} · "
        "seasonal naive is the baseline."
    )
    st.dataframe(
        summary.rename(
            columns={
                "model": "Model",
                "mean_mae": "Mean MAE",
                "mean_rmse": "Mean RMSE",
                "mean_rmsle": "Mean RMSLE",
                "origins_better_than_seasonal_naive": "Origins beating baseline",
                "best_rmsle_origins": "Best RMSLE origins",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    metric_chart = px.line(
        origin_metrics,
        x="origin_date",
        y="rmsle",
        color="model",
        markers=True,
        template="plotly_white",
        title="RMSLE at each historical forecast origin",
    )
    metric_chart.update_layout(
        xaxis_title="Forecast origin",
        yaxis_title="RMSLE (lower is better)",
        legend_title="",
    )
    st.plotly_chart(metric_chart, width="stretch")

    bias_chart = px.bar(
        portfolio_totals,
        x="origin_date",
        y="bias_percent",
        color="model",
        barmode="group",
        template="plotly_white",
        title="Forecast total-volume bias by origin",
    )
    bias_chart.add_hline(y=0, line_dash="dash", line_color="gray")
    bias_chart.update_layout(
        xaxis_title="Forecast origin",
        yaxis_title="Forecast bias (% of actual; negative is underforecast)",
        legend_title="",
    )
    st.plotly_chart(bias_chart, width="stretch")

    st.subheader("Largest store/family errors")
    display_columns = [
        "origin_date",
        "date",
        "model",
        "store_nbr",
        "family",
        "actual",
        "prediction",
        "absolute_error",
        "onpromotion",
        "holiday_event_available",
    ]
    st.dataframe(
        largest_errors.nlargest(20, "absolute_error").loc[:, display_columns],
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Large errors are review signals, not proof of bad data or of a "
        "promotion/holiday effect. The available source does not establish "
        "whether every future covariate was known at each historical origin."
    )


def main() -> None:
    st.set_page_config(
        page_title="PromoCast | Retail Intelligence",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .stApp { background: #f5f6fb; }
        [data-testid="stMetric"] {
            background: linear-gradient(135deg, #ffffff, #f8f6ff);
            border: 1px solid #e8e4f5;
            padding: 1rem 1.05rem;
            border-radius: 0.75rem;
            min-height: 7rem;
        }
        [data-testid="stMetricValue"] {
            font-size: clamp(1.05rem, 2.4vw, 1.65rem) !important;
            font-weight: 700;
        }
        [data-testid="stMetricLabel"] { font-size: 0.78rem; }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #21183f, #30225f);
        }
        section[data-testid="stSidebar"] {
            width: 15rem !important;
            min-width: 15rem !important;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label { color: #f5f2ff; }
        [data-testid="stSidebar"] [role="radiogroup"] label {
            border-radius: 0.65rem;
            padding: 0.35rem 0.55rem;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
            background: #684ce0;
        }
        [data-testid="stSidebar"] button {
            background: #6045c8;
            border-color: #7967d3;
            color: #ffffff;
        }
        [data-testid="stSidebar"] button p { color: #ffffff; }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
            color: #c9c1e3;
        }
        [data-testid="stMain"] h1,
        [data-testid="stMain"] h2,
        [data-testid="stMain"] h3 { color: #21183f; letter-spacing: -0.02em; }
        [data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(255, 255, 255, 0.88);
            border-color: #e8e5f1;
            border-radius: 0.85rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.title("PromoCast")
    st.sidebar.caption("Retail analytics data source")
    local_csv_bundle_available = all(
        (RAW_DATA_DIR / filename).is_file()
        for filename in DATASET_FILES.values()
    )
    default_data_source_index = (
        0 if local_csv_bundle_available else int(database_url_configured())
    )
    data_source = st.sidebar.radio(
        "Sales data source",
        ("CSV files", "PostgreSQL"),
        index=default_data_source_index,
        key="sales_data_source",
    )
    if data_source == "PostgreSQL" and st.sidebar.button(
        "Test PostgreSQL connection"
    ):
        try:
            database_info = verify_database_connection()
        except DatabaseConfigurationError as error:
            st.sidebar.error(str(error))
        except psycopg2.Error:
            st.sidebar.error(
                "Could not connect to PostgreSQL. Check that the server is "
                "running and PROMOCAST_DATABASE_URL targets the intended database."
            )
        else:
            st.sidebar.success(
                f"Connected to {database_info.database} "
                f"(schema: {database_info.schema or 'none'})."
            )

    selected_postgres_version_id: str | None = None
    if data_source == "PostgreSQL":
        try:
            dataset_versions = list_postgres_dataset_versions()
        except DatabaseConfigurationError as error:
            st.sidebar.error(str(error))
            st.stop()
        except psycopg2.Error as error:
            st.sidebar.error(
                "Could not list saved PostgreSQL data versions. "
                f"Details: {str(error).splitlines()[0]}"
            )
            st.stop()

        if not dataset_versions:
            st.sidebar.error("No saved PostgreSQL dataset versions are available.")
            st.stop()
        version_labels = {
            version.version_id: version.display_label
            for version in dataset_versions
        }
        version_ids = list(version_labels)
        if st.session_state.get("postgres_dataset_version_id") not in version_ids:
            st.session_state["postgres_dataset_version_id"] = version_ids[0]
        selected_postgres_version_id = st.sidebar.selectbox(
            "Saved sales data version",
            version_ids,
            format_func=version_labels.__getitem__,
            key="postgres_dataset_version_id",
        )

        saved_upload_message = st.session_state.pop(
            "postgres_upload_success_message",
            None,
        )
        if saved_upload_message:
            st.sidebar.success(saved_upload_message)

        if not dataset_uploads_enabled():
            st.sidebar.caption(
                "Dataset uploads are disabled for this deployment."
            )

        with st.sidebar.expander("Upload a new dataset version"):
            uploads_enabled = dataset_uploads_enabled()
            if not uploads_enabled:
                st.caption(
                    "Enable PROMOCAST_ENABLE_UPLOADS only in a trusted deployment."
                )
            st.caption(
                "Upload all six source CSVs. The data is checked before saving; "
                "existing versions are retained. This changes dashboard data, "
                "not the saved forecast model."
            )
            upload_generation = st.session_state.get(
                "postgres_upload_generation",
                0,
            )
            uploaded_files = st.file_uploader(
                "Required CSV files",
                type=["csv"],
                accept_multiple_files=True,
                key=f"postgres_dataset_upload_{upload_generation}",
                disabled=not uploads_enabled,
            )
            uploaded_names = [Path(upload.name).name for upload in uploaded_files]
            expected_names = set(DATASET_FILES.values())
            if uploaded_files and set(uploaded_names) != expected_names:
                missing_names = sorted(expected_names - set(uploaded_names))
                unexpected_names = sorted(set(uploaded_names) - expected_names)
                details = []
                if missing_names:
                    details.append("missing " + ", ".join(missing_names))
                if unexpected_names:
                    details.append("unexpected " + ", ".join(unexpected_names))
                st.warning("Please select the full set of required files: " + "; ".join(details))
            if st.button(
                "Validate and save new version",
                disabled=(
                    not uploads_enabled
                    or len(uploaded_names) != len(expected_names)
                    or set(uploaded_names) != expected_names
                ),
                key="save_postgres_dataset_version",
            ):
                uploaded_payload = [
                    (Path(upload.name).name, upload.getvalue())
                    for upload in uploaded_files
                ]
                with st.spinner(
                    "Checking the files and saving a separate PostgreSQL version..."
                ):
                    try:
                        import_result = save_uploaded_dataset_version(uploaded_payload)
                    except (DataValidationError, DatasetVersionError) as error:
                        st.error(f"The uploaded data was not saved: {error}")
                    except PostgresIngestionError as error:
                        st.error(f"The uploaded data was not saved: {error}")
                    except DatabaseConfigurationError as error:
                        st.error(str(error))
                    except psycopg2.Error as error:
                        st.error(
                            "PostgreSQL could not save this dataset version. "
                            f"Details: {str(error).splitlines()[0]}"
                        )
                    else:
                        version = import_result.version
                        row_count = (
                            import_result.import_report.source_row_counts["train"]
                            + import_result.import_report.source_row_counts["test"]
                        )
                        st.session_state["postgres_dataset_version_id"] = (
                            version.version_id
                        )
                        st.session_state["postgres_upload_generation"] = (
                            upload_generation + 1
                        )
                        st.session_state["postgres_upload_success_message"] = (
                            f"Saved {version.display_name} as a separate version "
                            f"({row_count:,} sales rows). Previous versions were kept."
                        )
                        _load_postgres_dashboard_data.clear()
                        st.rerun()

    required_raw_files = [
        RAW_DATA_DIR / name
        for name in (
            "train.csv",
            "test.csv",
            "stores.csv",
            "oil.csv",
            "holidays_events.csv",
            "transactions.csv",
        )
    ]
    missing_raw = [path.name for path in required_raw_files if not path.is_file()]
    if data_source == "CSV files" and missing_raw:
        st.error(
            "Some sales files are unavailable. Please ask the dashboard owner "
            "to restore: " + ", ".join(missing_raw)
        )
        st.stop()

    with st.spinner("Loading sales summaries..."):
        try:
            if data_source == "PostgreSQL":
                if selected_postgres_version_id is None:
                    st.error("Choose a saved PostgreSQL data version.")
                    st.stop()
                tables = _load_postgres_dashboard_data(
                    selected_postgres_version_id
                )
            else:
                tables = _load_dashboard_data(str(RAW_DATA_DIR))
        except DatabaseConfigurationError as error:
            st.error(str(error))
            st.stop()
        except psycopg2.Error as error:
            detail = str(error).splitlines()[0]
            st.error(
                "PostgreSQL could not load dashboard data. Check the connection "
                f"and that the v2 schema is imported. Details: {detail}"
            )
            st.stop()

    required_artifacts = [
        ARTIFACT_ROOT / "future_forecasts.csv",
        ARTIFACT_ROOT / "run_metadata.json",
    ]
    missing_artifacts = [path for path in required_artifacts if not path.is_file()]
    if missing_artifacts:
        st.error(
            "The sales estimate is unavailable. Please ask the dashboard owner "
            "to refresh it."
        )
        st.stop()
    forecast, metadata = _load_forecasts(str(ARTIFACT_ROOT))
    required_forecast_columns = {
        "date",
        "store_nbr",
        "family",
        "model",
        "prediction",
    }
    if (
        forecast.empty
        or "actual" in forecast.columns
        or not required_forecast_columns.issubset(forecast.columns)
    ):
        st.error("The sales estimate is incomplete. Please ask the dashboard owner.")
        st.stop()

    summary = tables["summary"]
    selected_page = st.sidebar.radio(
        "Explore",
        PAGES,
        label_visibility="collapsed",
        key="dashboard_page",
    )
    date_min = pd.Timestamp(summary["training_start"]).date()
    date_max = pd.Timestamp(summary["training_end"]).date()
    heading_column, filter_column = st.columns([1.6, 1])
    with heading_column:
        if selected_page == "Business Overview":
            st.title("Welcome to PromoCast!")
            st.caption("Your retail performance at a glance")
        else:
            st.title(selected_page)
    with filter_column:
        selected_dates = st.date_input(
            "Sales period",
            value=(date_min, date_max),
            min_value=date_min,
            max_value=date_max,
        )
    if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:
        start_date, end_date = selected_dates
    elif isinstance(selected_dates, date):
        start_date = end_date = selected_dates
    else:
        start_date, end_date = date_min, date_max
    if st.sidebar.button("Reload sales data"):
        if data_source == "PostgreSQL":
            _load_postgres_dashboard_data.clear()
        else:
            _load_dashboard_data.clear()
        st.rerun()
    if data_source == "PostgreSQL":
        st.sidebar.caption("Switch to CSV files to refresh the local estimate.")
    elif st.sidebar.button("Refresh sales estimate"):
        with st.spinner("Updating the sales estimate from available data..."):
            history, known_future = load_forecast_inputs(RAW_DATA_DIR)
            refreshed_forecast = forecast_with_saved_models(
                history,
                known_future,
                ARTIFACT_ROOT,
            )
            refreshed_forecast.to_csv(
                ARTIFACT_ROOT / "future_forecasts.csv",
                index=False,
            )
            _load_forecasts.clear()
        st.rerun()

    st.sidebar.divider()
    st.sidebar.caption(
        "Forecast estimate is loaded from the local saved artifact."
    )
    st.sidebar.caption(
        f"Source period: {summary['training_start']}–{summary['training_end']} · "
        f"{summary['store_count']} stores · {summary['family_count']} families"
    )

    if selected_page == "Business Overview":
        _render_business_overview(
            tables,
            start_date,
            end_date,
            forecast,
            metadata,
        )
    elif selected_page == "Sales & Product Analysis":
        st.caption("Compare sales across product families and dates.")
        _render_sales_products(tables, start_date, end_date)
    elif selected_page == "Store Performance":
        st.caption("Compare recorded sales across store locations.")
        _render_store_performance(tables, start_date, end_date)
    elif selected_page == "Promotion & Holiday Insights":
        st.caption("Compare recorded sales by promotion and holiday records.")
        _render_promotion_holidays(tables, start_date, end_date)
    elif selected_page == "16-Day Demand Planning":
        _render_demand_planning(tables, forecast, metadata)
    elif selected_page == "Historical Forecast Replay":
        _render_historical_replay()
    elif selected_page == "Model Reliability":
        _render_model_reliability()
    else:
        st.caption(f"Sales records from {start_date} through {end_date}.")
        _render_sales_highlights(tables, start_date, end_date)
    st.caption(
        "Recorded sales are in USD and come from the downloaded data files. "
        "Estimates are identified separately and are not observed results."
    )


if __name__ == "__main__":
    main()
