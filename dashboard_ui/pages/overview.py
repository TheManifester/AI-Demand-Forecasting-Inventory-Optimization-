"""Overview Dashboard page."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard_ui.components import (
    render_empty_state,
    render_kpi_card,
    render_page_header,
    render_section_header,
)
from dashboard_ui.data_loader import classify_stock_status
from dashboard_ui.theme import (
    ACCENT_PRIMARY,
    ACCENT_SOFT,
    BORDER_STRONG,
    SERIES_ACTUAL,
    SERIES_FORECAST,
    SERIES_LIGHT_TEAL,
    SERIES_SECONDARY,
    style_plotly,
)


def render_overview(
    hist_filtered: pd.DataFrame,
    sim_filtered: pd.DataFrame,
    hist_all: pd.DataFrame,
    selected_stores: list[int],
    selected_items: list[int],
    start_date,
    end_date,
) -> None:
    """Render Overview page with 6 KPI cards and 5 interactive Plotly charts."""
    context_pill = (
        f"{len(selected_stores)} Stores  •  {len(selected_items)} Items  •  "
        f"{start_date} → {end_date}"
    )
    render_page_header(
        "Executive Overview",
        "Unified demand forecasting, historical sales velocity, and inventory health across your retail network.",
        context_pill=context_pill,
    )

    # --------------------------------------------------------------------------
    # KPI CALCULATIONS (100% from real filtered data; percentage deltas only when valid)
    # --------------------------------------------------------------------------
    total_stores = len(selected_stores)
    total_items = len(selected_items)

    total_sales = float(hist_filtered["sales"].sum()) if not hist_filtered.empty else 0.0
    sales_delta: str | None = None
    if not hist_filtered.empty and "date" in hist_filtered.columns:
        years = sorted(hist_filtered["date"].dt.year.unique())
        if len(years) >= 2:
            y_curr, y_prev = years[-1], years[-2]
            s_curr = hist_filtered[hist_filtered["date"].dt.year == y_curr]["sales"].sum()
            s_prev = hist_filtered[hist_filtered["date"].dt.year == y_prev]["sales"].sum()
            if s_prev > 0:
                pct = ((s_curr - s_prev) / s_prev) * 100.0
                sales_delta = f"{pct:+.1f}% ({y_curr} vs {y_prev})"

    avg_inv = (
        float(sim_filtered["inventory_after_demand"].mean())
        if not sim_filtered.empty and "inventory_after_demand" in sim_filtered.columns
        else None
    )
    inv_delta: str | None = None
    if not sim_filtered.empty and "date" in sim_filtered.columns:
        n_days = sim_filtered["date"].nunique()
        if n_days >= 14:
            daily_inv = sim_filtered.groupby("date")["inventory_after_demand"].mean().sort_index()
            mid = len(daily_inv) // 2
            first_half = daily_inv.iloc[:mid].mean()
            second_half = daily_inv.iloc[mid:].mean()
            if first_half > 0:
                inv_delta = f"{((second_half - first_half) / first_half) * 100:+.1f}% 2nd half"

    forecast_demand = (
        float(sim_filtered["predicted_demand"].sum())
        if not sim_filtered.empty and "predicted_demand" in sim_filtered.columns
        else None
    )
    forecast_delta: str | None = None
    if forecast_demand is not None and not hist_all.empty and not sim_filtered.empty:
        sim_min = sim_filtered["date"].min()
        sim_max = sim_filtered["date"].max()
        prior_start = sim_min - pd.DateOffset(years=1)
        prior_end = sim_max - pd.DateOffset(years=1)
        prior_hist = hist_all[
            (hist_all["store"].isin(selected_stores))
            & (hist_all["item"].isin(selected_items))
            & (hist_all["date"] >= prior_start)
            & (hist_all["date"] <= prior_end)
        ]
        if not prior_hist.empty:
            prior_sum = float(prior_hist["sales"].sum())
            if prior_sum > 0:
                pct = ((forecast_demand - prior_sum) / prior_sum) * 100.0
                forecast_delta = f"{pct:+.1f}% vs prior-year period"

    low_stock_count: int | None = None
    total_skus_latest = 0
    low_stock_status = "Healthy Stock"
    if not sim_filtered.empty:
        latest_date = sim_filtered["date"].max()
        latest_snap = sim_filtered[sim_filtered["date"] == latest_date].copy()
        latest_snap["stock_status"] = classify_stock_status(latest_snap)
        total_skus_latest = len(latest_snap)
        low_stock_count = int((latest_snap["stock_status"] == "Low Stock").sum())
        near_count = int((latest_snap["stock_status"] == "Near Reorder").sum())
        if low_stock_count > 0:
            low_stock_status = "Low Stock"
        elif near_count > 0:
            low_stock_status = "Near Reorder"
        else:
            low_stock_status = "Healthy Stock"

    # Render 6 KPI cards in two balanced 3-card rows
    r1c1, r1c2, r1c3 = st.columns(3, gap="medium")
    with r1c1:
        render_kpi_card(
            "Total Stores",
            f"{total_stores:,}",
            subtitle="Selected active retail locations",
            icon_name="store",
        )
    with r1c2:
        render_kpi_card(
            "Total Items",
            f"{total_items:,}",
            subtitle="Selected product SKUs tracked",
            icon_name="package",
        )
    with r1c3:
        render_kpi_card(
            "Total Sales",
            f"{total_sales:,.0f}" if not hist_filtered.empty else "--",
            subtitle="Historical units sold in window" if not hist_filtered.empty else "No historical actuals in date window",
            icon_name="trending",
            delta_text=sales_delta,
        )

    st.markdown('<div style="height: 12px;"></div>', unsafe_allow_html=True)

    r2c1, r2c2, r2c3 = st.columns(3, gap="medium")
    with r2c1:
        render_kpi_card(
            "Average Inventory",
            f"{avg_inv:,.1f}" if avg_inv is not None else "--",
            subtitle="Mean units on hand per SKU-day" if avg_inv is not None else "No simulation rows in date window",
            icon_name="layers",
            delta_text=inv_delta,
        )
    with r2c2:
        render_kpi_card(
            "Forecasted Demand",
            f"{forecast_demand:,.0f}" if forecast_demand is not None else "--",
            subtitle="Predicted units across forecast horizon" if forecast_demand is not None else "No forecast rows in date window",
            icon_name="activity",
            delta_text=forecast_delta,
        )
    with r2c3:
        if low_stock_count is not None and total_skus_latest > 0:
            pct_low = (low_stock_count / total_skus_latest) * 100.0
            render_kpi_card(
                "Low Stock Items",
                f"{low_stock_count:,}",
                subtitle=f"of {total_skus_latest:,} SKUs ({pct_low:.1f}%) below reorder point",
                icon_name="alert",
                stock_status=low_stock_status,
            )
        else:
            render_kpi_card(
                "Low Stock Items",
                "--",
                subtitle="No simulation snapshot in selected window",
                icon_name="alert",
            )

    st.markdown('<div style="height: 18px;"></div>', unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # CHART 1: ACTUAL VS FORECASTED DEMAND (FULL WIDTH)
    # --------------------------------------------------------------------------
    render_section_header(
        "Demand Continuity: Actual vs. Forecasted Demand",
        "Recent historical actual sales seamlessly transitioning into XGBoost forecasted demand.",
    )
    if not hist_filtered.empty or not sim_filtered.empty:
        fig_avf = go.Figure()

        if not hist_filtered.empty:
            hist_daily = (
                hist_filtered.groupby("date", as_index=False)["sales"]
                .sum()
                .sort_values("date")
            )
            # Show up to last 180 days of filtered historical actuals so forecast transition is crisp
            if len(hist_daily) > 180:
                hist_plot = hist_daily.tail(180)
            else:
                hist_plot = hist_daily

            fig_avf.add_trace(
                go.Scatter(
                    x=hist_plot["date"],
                    y=hist_plot["sales"],
                    mode="lines",
                    name="Actual Sales (Historical)",
                    line=dict(color=SERIES_ACTUAL, width=2),
                    hovertemplate="<b>Actual Sales</b><br>Date: %{x|%Y-%m-%d}<br>Units: %{y:,.0f}<extra></extra>",
                )
            )

        if not sim_filtered.empty:
            sim_daily = (
                sim_filtered.groupby("date", as_index=False)["predicted_demand"]
                .sum()
                .sort_values("date")
            )
            fig_avf.add_trace(
                go.Scatter(
                    x=sim_daily["date"],
                    y=sim_daily["predicted_demand"],
                    mode="lines",
                    name="Forecasted Demand (XGBoost)",
                    line=dict(color=SERIES_FORECAST, width=2.4),
                    fill="tozeroy",
                    fillcolor="rgba(20, 184, 166, 0.10)",
                    hovertemplate="<b>Forecasted Demand</b><br>Date: %{x|%Y-%m-%d}<br>Predicted: %{y:,.1f} units<extra></extra>",
                )
            )
            if not hist_filtered.empty:
                split_ts = pd.Timestamp(sim_daily["date"].min())
                fig_avf.add_vline(
                    x=split_ts,
                    line_width=1.5,
                    line_dash="dot",
                    line_color=BORDER_STRONG,
                )
                fig_avf.add_annotation(
                    x=split_ts,
                    y=1.0,
                    yref="paper",
                    text="Forecast Horizon Start",
                    showarrow=False,
                    xanchor="left",
                    xshift=6,
                    font=dict(size=11, color=ACCENT_PRIMARY),
                )

        style_plotly(
            fig_avf,
            title="Daily Actual Sales (Trailing 180d) vs. Forecasted Demand",
            x_title="Date",
            y_title="Total Units",
            height=380,
        )
        st.plotly_chart(fig_avf, width="stretch")
    else:
        render_empty_state(
            "No demand records in current filter",
            "Adjust the Date Range, Store, or Item filters in the sidebar to view actual and forecasted demand.",
        )

    # --------------------------------------------------------------------------
    # CHARTS 2 & 3: SALES TREND OVER TIME + DEMAND BY STORE
    # --------------------------------------------------------------------------
    c_left, c_right = st.columns(2, gap="medium")

    with c_left:
        if not hist_filtered.empty:
            span_days = (hist_filtered["date"].max() - hist_filtered["date"].min()).days
            if span_days > 180:
                trend_df = (
                    hist_filtered.assign(period=hist_filtered["date"].dt.to_period("M").dt.to_timestamp())
                    .groupby("period", as_index=False)["sales"]
                    .sum()
                    .sort_values("period")
                )
                trend_df["rolling_avg"] = trend_df["sales"].rolling(3, min_periods=1).mean()
                x_label, title_str, roll_name = "Month", "Monthly Sales Trend Over Time", "3-Month Rolling Avg"
            else:
                trend_df = (
                    hist_filtered.groupby("date", as_index=False)["sales"]
                    .sum()
                    .sort_values("date")
                    .rename(columns={"date": "period"})
                )
                trend_df["rolling_avg"] = trend_df["sales"].rolling(7, min_periods=1).mean()
                x_label, title_str, roll_name = "Date", "Daily Sales Trend Over Time", "7-Day Rolling Avg"

            fig_trend = go.Figure()
            fig_trend.add_trace(
                go.Scatter(
                    x=trend_df["period"],
                    y=trend_df["sales"],
                    mode="lines",
                    name="Sales Volume",
                    line=dict(color=SERIES_ACTUAL, width=1.8),
                    hovertemplate="Period: %{x|%Y-%m-%d}<br>Sales: %{y:,.0f} units<extra></extra>",
                )
            )
            fig_trend.add_trace(
                go.Scatter(
                    x=trend_df["period"],
                    y=trend_df["rolling_avg"],
                    mode="lines",
                    name=roll_name,
                    line=dict(color=ACCENT_PRIMARY, width=2.4),
                    hovertemplate=f"{roll_name}: %{{y:,.0f}} units<extra></extra>",
                )
            )
            style_plotly(fig_trend, title_str, x_label, "Units Sold", height=360)
            st.plotly_chart(fig_trend, width="stretch")
        else:
            render_empty_state(
                "No historical sales in selected window",
                "Historical sales span 2013-01-01 to 2017-12-31. Expand the date filter to view sales trends.",
            )

    with c_right:
        if not sim_filtered.empty:
            store_df = (
                sim_filtered.groupby("store", as_index=False)["predicted_demand"]
                .sum()
                .sort_values("predicted_demand", ascending=False)
            )
            store_df["store_label"] = "Store " + store_df["store"].astype(str)
            fig_store = go.Figure()
            fig_store.add_trace(
                go.Bar(
                    x=store_df["store_label"],
                    y=store_df["predicted_demand"],
                    name="Forecasted Demand",
                    marker_color=ACCENT_PRIMARY,
                    hovertemplate="<b>%{x}</b><br>Forecasted Demand: %{y:,.0f} units<extra></extra>",
                )
            )
            style_plotly(
                fig_store,
                "Forecasted Demand by Store",
                "Store",
                "Predicted Demand (Units)",
                height=360,
                show_legend=False,
                hovermode="closest",
            )
            st.plotly_chart(fig_store, width="stretch")
        elif not hist_filtered.empty:
            store_df = (
                hist_filtered.groupby("store", as_index=False)["sales"]
                .sum()
                .sort_values("sales", ascending=False)
            )
            store_df["store_label"] = "Store " + store_df["store"].astype(str)
            fig_store = go.Figure()
            fig_store.add_trace(
                go.Bar(
                    x=store_df["store_label"],
                    y=store_df["sales"],
                    name="Historical Sales",
                    marker_color=ACCENT_PRIMARY,
                    hovertemplate="<b>%{x}</b><br>Total Sales: %{y:,.0f} units<extra></extra>",
                )
            )
            style_plotly(
                fig_store,
                "Historical Demand by Store",
                "Store",
                "Total Sales (Units)",
                height=360,
                show_legend=False,
                hovermode="closest",
            )
            st.plotly_chart(fig_store, width="stretch")
        else:
            render_empty_state(
                "No store demand data",
                "Select at least one store and date window with sales or forecast data.",
            )

    # --------------------------------------------------------------------------
    # CHARTS 4 & 5: TOP SELLING ITEMS + INVENTORY DISTRIBUTION
    # --------------------------------------------------------------------------
    c_bot_left, c_bot_right = st.columns(2, gap="medium")

    with c_bot_left:
        source_df = hist_filtered if not hist_filtered.empty else sim_filtered
        metric_col = "sales" if not hist_filtered.empty else "predicted_demand"
        metric_label = "Actual Sales" if not hist_filtered.empty else "Forecasted Demand"

        if not source_df.empty and metric_col in source_df.columns:
            top_items = (
                source_df.groupby("item", as_index=False)[metric_col]
                .sum()
                .sort_values(metric_col, ascending=False)
                .head(10)
            )
            top_items["item_label"] = "Item " + top_items["item"].astype(str)
            fig_items = go.Figure()
            fig_items.add_trace(
                go.Bar(
                    y=top_items["item_label"],
                    x=top_items[metric_col],
                    orientation="h",
                    marker_color=SERIES_LIGHT_TEAL,
                    hovertemplate=f"<b>%{{y}}</b><br>{metric_label}: %{{x:,.0f}} units<extra></extra>",
                )
            )
            style_plotly(
                fig_items,
                f"Top 10 Items by {metric_label}",
                f"{metric_label} (Units)",
                "Product SKU",
                height=360,
                show_legend=False,
                hovermode="closest",
            )
            fig_items.update_yaxes(autorange="reversed")
            st.plotly_chart(fig_items, width="stretch")
        else:
            render_empty_state(
                "No item volume data",
                "Adjust the active filters to inspect top selling items.",
            )

    with c_bot_right:
        if not sim_filtered.empty and "inventory_after_demand" in sim_filtered.columns:
            inv_vals = sim_filtered["inventory_after_demand"].dropna()
            mean_inv = float(inv_vals.mean())
            mean_rop = (
                float(sim_filtered["reorder_point"].mean())
                if "reorder_point" in sim_filtered.columns
                else None
            )

            fig_dist = go.Figure()
            fig_dist.add_trace(
                go.Histogram(
                    x=inv_vals,
                    nbinsx=35,
                    name="SKU-Day Observations",
                    marker=dict(color=ACCENT_SOFT, line=dict(color=ACCENT_PRIMARY, width=0.6)),
                    hovertemplate="Inventory Band: %{x:.0f} units<br>Observations: %{y:,}<extra></extra>",
                )
            )
            fig_dist.add_vline(
                x=mean_inv,
                line_width=2,
                line_dash="dash",
                line_color=SERIES_SECONDARY,
                annotation_text=f"Mean Inv: {mean_inv:.1f}",
                annotation_position="top right",
                annotation_font=dict(size=11, color=SERIES_SECONDARY),
            )
            if mean_rop is not None:
                fig_dist.add_vline(
                    x=mean_rop,
                    line_width=2,
                    line_dash="dot",
                    line_color=ACCENT_PRIMARY,
                    annotation_text=f"Mean ROP: {mean_rop:.1f}",
                    annotation_position="top left",
                    annotation_font=dict(size=11, color=ACCENT_PRIMARY),
                )

            style_plotly(
                fig_dist,
                "Inventory Level Distribution (After Daily Demand)",
                "Inventory On-Hand (Units)",
                "Frequency (Store-Item-Days)",
                height=360,
                show_legend=False,
                hovermode="closest",
            )
            st.plotly_chart(fig_dist, width="stretch")
        else:
            render_empty_state(
                "No inventory distribution available",
                "Simulation inventory data covers 2018-01-01 to 2018-03-31.",
            )
