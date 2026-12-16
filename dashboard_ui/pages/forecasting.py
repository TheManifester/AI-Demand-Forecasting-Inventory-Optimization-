"""Demand Forecasting page."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard_ui.components import (
    render_empty_state,
    render_info_banner,
    render_kpi_card,
    render_page_header,
    render_section_header,
)
from dashboard_ui.data_loader import check_xgb_model_status, extract_notebook_model_metrics
from dashboard_ui.theme import (
    ACCENT_PRIMARY,
    BORDER_STRONG,
    SERIES_ACTUAL,
    SERIES_BASELINE,
    SERIES_FORECAST,
    style_plotly,
)


def render_forecasting(
    hist_all: pd.DataFrame,
    sim_all: pd.DataFrame,
    selected_stores: list[int],
    selected_items: list[int],
) -> None:
    """Render Demand Forecasting page with store/item/horizon/model controls."""
    render_page_header(
        "Demand Forecasting",
        "Inspect multi-horizon AI demand forecasts against historical actual sales per store and product SKU.",
        context_pill="Forecast Window: 2018-01-01 → 2018-03-31 (90 Days)",
    )

    if sim_all.empty:
        render_empty_state(
            "Forecast dataset unavailable",
            "Could not load inventory_simulation.csv. Verify data/processed/inventory_simulation.csv exists.",
        )
        return

    # --------------------------------------------------------------------------
    # LOCAL FORECASTING CONTROLS
    # --------------------------------------------------------------------------
    available_stores = sorted(sim_all["store"].unique())
    available_items = sorted(sim_all["item"].unique())
    default_store = selected_stores[0] if len(selected_stores) == 1 and selected_stores[0] in available_stores else "All Selected Stores"
    default_item = selected_items[0] if len(selected_items) == 1 and selected_items[0] in available_items else "All Selected Items"

    store_options: list[str | int] = ["All Selected Stores"] + available_stores
    item_options: list[str | int] = ["All Selected Items"] + available_items

    metrics_df = extract_notebook_model_metrics()
    xgb_status = check_xgb_model_status()

    c1, c2, c3, c4 = st.columns([1.1, 1.1, 1.1, 1.4], gap="medium")
    with c1:
        store_choice = st.selectbox(
            "Target Store",
            options=store_options,
            index=store_options.index(default_store) if default_store in store_options else 0,
            format_func=lambda x: x if isinstance(x, str) else f"Store {x}",
        )
    with c2:
        item_choice = st.selectbox(
            "Target Item (SKU)",
            options=item_options,
            index=item_options.index(default_item) if default_item in item_options else 0,
            format_func=lambda x: x if isinstance(x, str) else f"Item {x}",
        )
    with c3:
        max_days = int(sim_all["date"].nunique())
        horizon_options = [d for d in (7, 14, 30, 60, 90) if d <= max_days] or [max_days]
        horizon_days = st.select_slider(
            "Forecast Horizon (Days)",
            options=horizon_options,
            value=horizon_options[-1],
        )
    with c4:
        model_options = ["XGBoost (Deployed 90-Day Forecast)"]
        if not metrics_df.empty:
            model_options.append("Historical Mean Reference (Benchmark)")
        model_choice = st.selectbox(
            "Forecast Model View",
            options=model_options,
            help="Deployed simulation forecasts were generated recursively with XGBoost (models/my_model.pkl). LightGBM & Tuned XGBoost evaluation results are available on the Model Performance page.",
        )

    target_stores = selected_stores if store_choice == "All Selected Stores" else [int(store_choice)]
    target_items = selected_items if item_choice == "All Selected Items" else [int(item_choice)]

    sim_sub = sim_all[
        sim_all["store"].isin(target_stores) & sim_all["item"].isin(target_items)
    ].copy()

    if sim_sub.empty:
        render_empty_state(
            "No forecast records match selection",
            "Select a valid store and item combination.",
        )
        return

    forecast_start = sim_sub["date"].min()
    forecast_end = forecast_start + pd.Timedelta(days=horizon_days - 1)
    sim_horizon = sim_sub[(sim_sub["date"] >= forecast_start) & (sim_sub["date"] <= forecast_end)].copy()

    # Aggregate daily forecast
    agg_dict = {"predicted_demand": "sum"}
    if "historical_mean" in sim_horizon.columns:
        agg_dict["historical_mean"] = "sum"
    daily_fc = sim_horizon.groupby("date", as_index=False).agg(agg_dict).sort_values("date")

    # Trailing historical actuals (last 180 days from train.csv)
    hist_sub = pd.DataFrame()
    if not hist_all.empty:
        hist_sub = hist_all[
            hist_all["store"].isin(target_stores) & hist_all["item"].isin(target_items)
        ]
    daily_hist = pd.DataFrame()
    if not hist_sub.empty:
        daily_hist = (
            hist_sub.groupby("date", as_index=False)["sales"]
            .sum()
            .sort_values("date")
            .tail(180)
        )

    # --------------------------------------------------------------------------
    # FORECAST SUMMARY & TREND INDICATORS
    # --------------------------------------------------------------------------
    total_fc = float(daily_fc["predicted_demand"].sum())
    avg_daily_fc = float(daily_fc["predicted_demand"].mean())
    peak_row = daily_fc.loc[daily_fc["predicted_demand"].idxmax()]
    peak_val = float(peak_row["predicted_demand"])
    peak_date_str = peak_row["date"].strftime("%Y-%m-%d")

    trend_delta: str | None = None
    if not daily_hist.empty:
        hist_recent_mean = float(daily_hist.tail(horizon_days)["sales"].mean())
        if hist_recent_mean > 0:
            pct = ((avg_daily_fc - hist_recent_mean) / hist_recent_mean) * 100.0
            trend_delta = f"{pct:+.1f}% vs trailing {min(horizon_days, len(daily_hist))}d avg"

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            f"{horizon_days}-Day Forecast",
            f"{total_fc:,.1f}",
            subtitle="Total predicted demand (units)",
            icon_name="activity",
        )
    with k2:
        render_kpi_card(
            "Avg Daily Forecast",
            f"{avg_daily_fc:,.1f}",
            subtitle="Predicted units per day",
            icon_name="trending",
            delta_text=trend_delta,
        )
    with k3:
        render_kpi_card(
            "Peak Demand Day",
            f"{peak_val:,.1f}",
            subtitle=f"Expected on {peak_date_str}",
            icon_name="layers",
        )
    with k4:
        first_w = daily_fc.head(min(7, len(daily_fc)))["predicted_demand"].mean()
        last_w = daily_fc.tail(min(7, len(daily_fc)))["predicted_demand"].mean()
        slope_pct = ((last_w - first_w) / first_w * 100.0) if first_w > 0 else 0.0
        direction = "Upward" if slope_pct > 1.5 else ("Downward" if slope_pct < -1.5 else "Stable")
        render_kpi_card(
            "Horizon Trajectory",
            direction,
            subtitle="Early vs. late window shift",
            icon_name="cpu",
            delta_text=f"{slope_pct:+.1f}% over {horizon_days}d",
        )

    st.markdown('<div style="height: 16px;"></div>', unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # ACTUAL VS PREDICTED DEMAND LINE CHART
    # --------------------------------------------------------------------------
    fig = go.Figure()

    if not daily_hist.empty:
        fig.add_trace(
            go.Scatter(
                x=daily_hist["date"],
                y=daily_hist["sales"],
                mode="lines",
                name="Historical Actual Sales",
                line=dict(color=SERIES_ACTUAL, width=2),
                hovertemplate="<b>Historical Actual</b><br>Date: %{x|%Y-%m-%d}<br>Sales: %{y:,.0f} units<extra></extra>",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=daily_fc["date"],
            y=daily_fc["predicted_demand"],
            mode="lines+markers" if horizon_days <= 30 else "lines",
            name="XGBoost Predicted Demand (Future)",
            line=dict(color=SERIES_FORECAST, width=2.5),
            marker=dict(size=5, color=SERIES_FORECAST),
            fill="tozeroy",
            fillcolor="rgba(20, 184, 166, 0.11)",
            hovertemplate="<b>Predicted Demand</b><br>Date: %{x|%Y-%m-%d}<br>Forecast: %{y:,.2f} units<extra></extra>",
        )
    )

    if model_choice == "Historical Mean Reference (Benchmark)" and "historical_mean" in daily_fc.columns:
        fig.add_trace(
            go.Scatter(
                x=daily_fc["date"],
                y=daily_fc["historical_mean"],
                mode="lines",
                name="Historical Daily Mean Baseline",
                line=dict(color=SERIES_BASELINE, width=1.8, dash="dash"),
                hovertemplate="<b>Historical Mean</b><br>Date: %{x|%Y-%m-%d}<br>Mean: %{y:,.2f} units<extra></extra>",
            )
        )

    # Shaded forecast zone and clear boundary
    fig.add_vrect(
        x0=daily_fc["date"].min(),
        x1=daily_fc["date"].max(),
        fillcolor="rgba(20, 184, 166, 0.04)",
        layer="below",
        line_width=0,
    )
    fig.add_vline(
        x=daily_fc["date"].min(),
        line_width=1.6,
        line_dash="dot",
        line_color=BORDER_STRONG,
    )
    fig.add_annotation(
        x=daily_fc["date"].min(),
        y=1.0,
        yref="paper",
        text="Future Forecast Zone →",
        showarrow=False,
        xanchor="left",
        xshift=6,
        font=dict(size=11, color=ACCENT_PRIMARY),
    )

    scope_label = (
        f"Store {store_choice}" if isinstance(store_choice, int) else "All Selected Stores"
    ) + " • " + (
        f"Item {item_choice}" if isinstance(item_choice, int) else "All Selected Items"
    )
    style_plotly(
        fig,
        title=f"Historical Actuals vs. {horizon_days}-Day Demand Forecast ({scope_label})",
        x_title="Date",
        y_title="Daily Demand (Units)",
        height=420,
    )
    st.plotly_chart(fig, width="stretch")

    # Model provenance note
    model_note = (
        f"Forecasts are generated by the trained XGBoost regressor ({xgb_status['model_type']}, "
        f"artifact size {xgb_status['size_kb']} KB) using recursive lag (1, 7, 14, 28) and rolling mean (7, 28) features. "
        "Note: LightGBM was benchmarked in training notebooks (see Model Performance), and Prophet is planned for future work."
    )
    render_info_banner("Forecast Model & Horizon Notes", model_note)

    # --------------------------------------------------------------------------
    # FORECAST VALUES TABLE & EXPORT
    # --------------------------------------------------------------------------
    render_section_header(
        "Daily Forecasted Demand Schedule",
        "Exact daily predicted values and cumulative demand across the selected forecast horizon.",
    )
    table_df = daily_fc.copy()
    table_df["cumulative_demand"] = table_df["predicted_demand"].cumsum()
    table_df["date"] = table_df["date"].dt.strftime("%Y-%m-%d")
    rename_map = {
        "date": "Date",
        "predicted_demand": "Forecasted Demand (Units)",
        "historical_mean": "Historical Daily Mean",
        "cumulative_demand": "Cumulative Forecast (Units)",
    }
    table_df = table_df.rename(columns={k: v for k, v in rename_map.items() if k in table_df.columns})

    col_cfg = {
        c: st.column_config.NumberColumn(c, format="%.2f")
        for c in table_df.columns
        if c != "Date"
    }
    st.dataframe(table_df, width="stretch", hide_index=True, column_config=col_cfg)

    csv_bytes = table_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"Download {horizon_days}-Day Forecast Schedule (CSV)",
        data=csv_bytes,
        file_name=f"demand_forecast_{horizon_days}d.csv",
        mime="text/csv",
    )
