"""Sales Analytics page."""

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
from dashboard_ui.theme import (
    ACCENT_PRIMARY,
    ACCENT_SOFT,
    SERIES_ACTUAL,
    SERIES_DEEP_TEAL,
    SERIES_LIGHT_TEAL,
    style_plotly,
)


def render_sales_analytics(
    hist_filtered: pd.DataFrame,
    selected_stores: list[int],
    selected_items: list[int],
    start_date,
    end_date,
) -> None:
    """Render Sales Analytics page driven by historical actual sales (train.csv)."""
    render_page_header(
        "Sales Analytics",
        "Analyze multi-year retail demand patterns, store performance, weekly seasonality, and SKU concentration.",
        context_pill=f"{len(selected_stores)} Stores • {len(selected_items)} Items • {start_date} → {end_date}",
    )

    if hist_filtered.empty:
        render_empty_state(
            "No historical sales records in selected date window",
            "Historical actual sales span 2013-01-01 to 2017-12-31. Expand your global date range to analyze historical sales.",
        )
        return

    # --------------------------------------------------------------------------
    # KPI STRIP
    # --------------------------------------------------------------------------
    total_sales = float(hist_filtered["sales"].sum())
    daily_totals = hist_filtered.groupby("date", as_index=False)["sales"].sum()
    avg_daily = float(daily_totals["sales"].mean())
    peak_row = daily_totals.loc[daily_totals["sales"].idxmax()]
    peak_day_val = float(peak_row["sales"])
    peak_day_str = peak_row["date"].strftime("%Y-%m-%d")

    store_totals = hist_filtered.groupby("store", as_index=False)["sales"].sum()
    top_store_row = store_totals.loc[store_totals["sales"].idxmax()]

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            "Cumulative Sales",
            f"{total_sales:,.0f}",
            subtitle="Total historical units sold",
            icon_name="trending",
        )
    with k2:
        render_kpi_card(
            "Avg Daily Volume",
            f"{avg_daily:,.1f}",
            subtitle=f"Across {len(daily_totals):,} active days",
            icon_name="activity",
        )
    with k3:
        render_kpi_card(
            "Peak Single-Day Sales",
            f"{peak_day_val:,.0f}",
            subtitle=f"Recorded on {peak_day_str}",
            icon_name="layers",
        )
    with k4:
        render_kpi_card(
            "Top Performing Store",
            f"Store {int(top_store_row['store'])}",
            subtitle=f"{top_store_row['sales']:,.0f} total units sold",
            icon_name="store",
        )

    st.markdown('<div style="height: 16px;"></div>', unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # MONTHLY SEASONALITY & DAY-OF-WEEK LIFT
    # --------------------------------------------------------------------------
    c1, c2 = st.columns([1.35, 1.0], gap="medium")

    with c1:
        monthly = (
            hist_filtered.assign(month_start=hist_filtered["date"].dt.to_period("M").dt.to_timestamp())
            .groupby("month_start", as_index=False)["sales"]
            .sum()
            .sort_values("month_start")
        )
        monthly["ma_6"] = monthly["sales"].rolling(6, min_periods=1).mean()

        fig_m = go.Figure()
        fig_m.add_trace(
            go.Bar(
                x=monthly["month_start"],
                y=monthly["sales"],
                name="Monthly Sales",
                marker_color=ACCENT_SOFT,
                hovertemplate="<b>%{x|%b %Y}</b><br>Sales: %{y:,.0f} units<extra></extra>",
            )
        )
        fig_m.add_trace(
            go.Scatter(
                x=monthly["month_start"],
                y=monthly["ma_6"],
                mode="lines",
                name="6-Month Moving Avg",
                line=dict(color=SERIES_LIGHT_TEAL, width=2.4),
                hovertemplate="6-Mo Avg: %{y:,.0f} units<extra></extra>",
            )
        )
        style_plotly(
            fig_m,
            "Monthly Sales Volume & Long-Term Seasonal Trend",
            "Month",
            "Total Units Sold",
            height=380,
        )
        st.plotly_chart(fig_m, width="stretch")

    with c2:
        dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        dow_df = (
            hist_filtered.assign(dow=hist_filtered["date"].dt.dayofweek)
            .groupby("dow", as_index=False)["sales"]
            .mean()
            .sort_values("dow")
        )
        dow_df["day_name"] = dow_df["dow"].map(lambda i: dow_names[int(i)])
        bar_colors = [
            ACCENT_PRIMARY if d in (5, 6) else SERIES_ACTUAL for d in dow_df["dow"]
        ]

        fig_dow = go.Figure()
        fig_dow.add_trace(
            go.Bar(
                x=dow_df["day_name"],
                y=dow_df["sales"],
                marker_color=bar_colors,
                hovertemplate="<b>%{x}</b><br>Avg Sales per SKU-Day: %{y:,.2f} units<extra></extra>",
            )
        )
        style_plotly(
            fig_dow,
            "Day-of-Week Demand Pattern (Weekends Highlighted)",
            "Day of Week",
            "Avg Units Sold / SKU-Day",
            height=380,
            show_legend=False,
            hovermode="closest",
        )
        st.plotly_chart(fig_dow, width="stretch")

    # --------------------------------------------------------------------------
    # STORE X ITEM DEMAND HEATMAP
    # --------------------------------------------------------------------------
    render_section_header(
        "Store × Item Demand Matrix",
        "Mean daily sales intensity across filtered stores and top 20 active items.",
    )
    top_20_items = (
        hist_filtered.groupby("item")["sales"]
        .sum()
        .sort_values(ascending=False)
        .head(20)
        .index.tolist()
    )
    heat_src = hist_filtered[hist_filtered["item"].isin(top_20_items)]
    pivot = (
        heat_src.pivot_table(
            index="store", columns="item", values="sales", aggfunc="mean"
        )
        .sort_index()
    )
    if not pivot.empty:
        fig_heat = go.Figure(
            data=go.Heatmap(
                z=pivot.values,
                x=[f"Item {c}" for c in pivot.columns],
                y=[f"Store {r}" for r in pivot.index],
                colorscale=[
                    [0.0, "#0f172a"],
                    [0.35, "#115e59"],
                    [0.70, "#14b8a6"],
                    [1.0, "#99f6e4"],
                ],
                hovertemplate="<b>%{y} • %{x}</b><br>Mean Daily Sales: %{z:.1f} units<extra></extra>",
                colorbar=dict(title="Avg Units/Day"),
            )
        )
        style_plotly(
            fig_heat,
            "Average Daily Sales Intensity by Store and Top Items",
            "Product SKU",
            "Store",
            height=390,
            show_legend=False,
            hovermode="closest",
        )
        st.plotly_chart(fig_heat, width="stretch")

    # --------------------------------------------------------------------------
    # STORE & ITEM BREAKDOWN
    # --------------------------------------------------------------------------
    b_left, b_right = st.columns(2, gap="medium")
    with b_left:
        st_df = store_totals.sort_values("sales", ascending=False).copy()
        st_df["store_label"] = "Store " + st_df["store"].astype(str)
        fig_s = go.Figure(
            go.Bar(
                x=st_df["store_label"],
                y=st_df["sales"],
                marker_color=ACCENT_PRIMARY,
                hovertemplate="<b>%{x}</b><br>Total Sales: %{y:,.0f} units<extra></extra>",
            )
        )
        style_plotly(
            fig_s,
            "Total Historical Sales by Store",
            "Store",
            "Units Sold",
            height=350,
            show_legend=False,
            hovermode="closest",
        )
        st.plotly_chart(fig_s, width="stretch")

    with b_right:
        it_df = (
            hist_filtered.groupby("item", as_index=False)["sales"]
            .sum()
            .sort_values("sales", ascending=False)
            .head(15)
        )
        it_df["item_label"] = "Item " + it_df["item"].astype(str)
        fig_i = go.Figure(
            go.Bar(
                y=it_df["item_label"],
                x=it_df["sales"],
                orientation="h",
                marker_color=SERIES_DEEP_TEAL,
                hovertemplate="<b>%{y}</b><br>Total Sales: %{x:,.0f} units<extra></extra>",
            )
        )
        style_plotly(
            fig_i,
            "Top 15 Items by Historical Sales Volume",
            "Units Sold",
            "Product SKU",
            height=350,
            show_legend=False,
            hovermode="closest",
        )
        fig_i.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_i, width="stretch")
