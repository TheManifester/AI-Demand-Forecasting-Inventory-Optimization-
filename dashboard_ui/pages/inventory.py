"""Inventory Management page."""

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
    status_badge_html,
)
from dashboard_ui.data_loader import LEAD_TIME_DAYS, SERVICE_LEVEL, Z_SCORE_95, classify_stock_status
from dashboard_ui.theme import (
    ACCENT_PRIMARY,
    SERIES_ACTUAL,
    SERIES_LIGHT_TEAL,
    SERIES_SECONDARY,
    STOCK_STATUS,
    style_plotly,
)


def render_inventory(
    sim_filtered: pd.DataFrame,
    recommended_orders: pd.DataFrame,
    selected_stores: list[int],
    selected_items: list[int],
    start_date,
    end_date,
) -> None:
    """Render Inventory Management using existing ROP, safety stock, and replenishment logic."""
    render_page_header(
        "Inventory Management & Replenishment",
        "Monitor stock health, safety stock coverage, reorder points, and actionable replenishment orders.",
        context_pill=f"Policy: {int(SERVICE_LEVEL*100)}% Service Level (Z={Z_SCORE_95}) • Lead Time: {LEAD_TIME_DAYS}d",
    )

    if sim_filtered.empty:
        render_empty_state(
            "No inventory simulation data in selected range",
            "Inventory simulation spans 2018-01-01 to 2018-03-31. Expand your date filter or reset filters to inspect stock positions.",
        )
        return

    latest_date = sim_filtered["date"].max()
    snapshot = sim_filtered[sim_filtered["date"] == latest_date].copy()
    snapshot["stock_status"] = classify_stock_status(snapshot)
    snapshot["overstock"] = snapshot["inventory_position"] > snapshot["target_inventory"]
    snapshot["rop_gap"] = snapshot["inventory_position"] - snapshot["reorder_point"]

    total_skus = len(snapshot)
    low_cnt = int((snapshot["stock_status"] == "Low Stock").sum())
    near_cnt = int((snapshot["stock_status"] == "Near Reorder").sum())
    healthy_cnt = int((snapshot["stock_status"] == "Healthy Stock").sum())
    overstock_cnt = int(snapshot["overstock"].sum())
    total_rec_qty = float(snapshot["recommended_order_qty"].sum())

    # --------------------------------------------------------------------------
    # INVENTORY HEALTH KPI STRIP (Red / Amber / Green strictly for stock status)
    # --------------------------------------------------------------------------
    k1, k2, k3, k4, k5 = st.columns(5, gap="medium")
    with k1:
        render_kpi_card(
            "Low Stock Alerts",
            f"{low_cnt:,}",
            subtitle=f"{(low_cnt / total_skus * 100):.1f}% of {total_skus} SKUs",
            icon_name="alert",
            stock_status="Low Stock",
        )
    with k2:
        render_kpi_card(
            "Near Reorder",
            f"{near_cnt:,}",
            subtitle="Within +15% of ROP",
            icon_name="alert",
            stock_status="Near Reorder",
        )
    with k3:
        render_kpi_card(
            "Healthy Stock",
            f"{healthy_cnt:,}",
            subtitle=f"{(healthy_cnt / total_skus * 100):.1f}% above buffer",
            icon_name="check",
            stock_status="Healthy Stock",
        )
    with k4:
        render_kpi_card(
            "Overstock SKUs",
            f"{overstock_cnt:,}",
            subtitle="Position > Target Inventory",
            icon_name="layers",
        )
    with k5:
        render_kpi_card(
            "Reorder Qty (Snapshot)",
            f"{total_rec_qty:,.0f}",
            subtitle=f"Units recommended on {latest_date.strftime('%Y-%m-%d')}",
            icon_name="package",
        )

    st.markdown('<div style="height: 16px;"></div>', unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # STOCK STATUS BREAKDOWN + SAFETY STOCK & ROP ANALYSIS
    # --------------------------------------------------------------------------
    c_left, c_right = st.columns([1, 1.5], gap="medium")

    with c_left:
        status_order = ["Low Stock", "Near Reorder", "Healthy Stock"]
        counts = [
            int((snapshot["stock_status"] == s).sum()) for s in status_order
        ]
        colors = [STOCK_STATUS[s]["color"] for s in status_order]
        pcts = [(c / total_skus * 100.0) if total_skus else 0.0 for c in counts]

        fig_status = go.Figure()
        fig_status.add_trace(
            go.Bar(
                x=status_order,
                y=counts,
                marker_color=colors,
                text=[f"{s}: {c} ({p:.1f}%)" for s, c, p in zip(status_order, counts, pcts)],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>SKUs: %{y:,}<extra></extra>",
            )
        )
        style_plotly(
            fig_status,
            f"Inventory Stock Status ({latest_date.strftime('%Y-%m-%d')})",
            "Stock Status Category",
            "Store–Item SKU Count",
            height=370,
            show_legend=False,
            hovermode="closest",
        )
        fig_status.update_yaxes(range=[0, max(counts) * 1.18 if counts else 10])
        st.plotly_chart(fig_status, width="stretch")

    with c_right:
        # Compare On-Hand, Inventory Position, Safety Stock, Reorder Point across top urgent SKUs
        urgent = snapshot.sort_values("rop_gap", ascending=True).head(12).copy()
        urgent["sku_label"] = "S" + urgent["store"].astype(str) + "-I" + urgent["item"].astype(str)

        fig_rop = go.Figure()
        fig_rop.add_trace(
            go.Bar(
                x=urgent["sku_label"],
                y=urgent["inventory_position"],
                name="Inventory Position",
                marker_color=ACCENT_PRIMARY,
                hovertemplate="<b>%{x}</b><br>Inv Position: %{y:,.1f} units<extra></extra>",
            )
        )
        fig_rop.add_trace(
            go.Scatter(
                x=urgent["sku_label"],
                y=urgent["reorder_point"],
                mode="lines+markers",
                name="Reorder Point (ROP)",
                line=dict(color=SERIES_SECONDARY, width=2),
                marker=dict(size=6, color=SERIES_SECONDARY),
                hovertemplate="<b>%{x}</b><br>Reorder Point: %{y:,.1f} units<extra></extra>",
            )
        )
        if "safety_stock" in urgent.columns and urgent["safety_stock"].notna().any():
            fig_rop.add_trace(
                go.Scatter(
                    x=urgent["sku_label"],
                    y=urgent["safety_stock"],
                    mode="lines+markers",
                    name="Safety Stock",
                    line=dict(color=SERIES_ACTUAL, width=1.8, dash="dot"),
                    marker=dict(size=5, color=SERIES_ACTUAL),
                    hovertemplate="<b>%{x}</b><br>Safety Stock: %{y:,.1f} units<extra></extra>",
                )
            )

        style_plotly(
            fig_rop,
            "Most Urgent SKUs: Inventory Position vs. Reorder Point & Safety Stock",
            "Store–Item SKU",
            "Units",
            height=370,
        )
        st.plotly_chart(fig_rop, width="stretch")

    # --------------------------------------------------------------------------
    # SINGLE-SKU INVENTORY TRAJECTORY EXPLORER
    # --------------------------------------------------------------------------
    render_section_header(
        "SKU Replenishment Simulation Trajectory",
        "Track daily on-hand inventory, inventory position, reorder point threshold, and target ceiling for any SKU.",
    )
    sku_pairs = (
        sim_filtered[["store", "item"]]
        .drop_duplicates()
        .sort_values(["store", "item"])
    )
    pair_labels = [f"Store {int(r.store)} — Item {int(r.item)}" for r in sku_pairs.itertuples()]
    selected_pair = st.selectbox("Select Store–Item SKU to Inspect", options=pair_labels, index=0)
    sel_store = int(selected_pair.split("—")[0].replace("Store", "").strip())
    sel_item = int(selected_pair.split("—")[1].replace("Item", "").strip())

    sku_traj = sim_filtered[
        (sim_filtered["store"] == sel_store) & (sim_filtered["item"] == sel_item)
    ].sort_values("date")

    if not sku_traj.empty:
        fig_traj = go.Figure()
        fig_traj.add_trace(
            go.Scatter(
                x=sku_traj["date"],
                y=sku_traj["inventory_after_demand"],
                mode="lines",
                name="On-Hand Inventory",
                line=dict(color=SERIES_ACTUAL, width=2),
                hovertemplate="Date: %{x|%Y-%m-%d}<br>On-Hand: %{y:,.1f} units<extra></extra>",
            )
        )
        fig_traj.add_trace(
            go.Scatter(
                x=sku_traj["date"],
                y=sku_traj["inventory_position"],
                mode="lines",
                name="Inventory Position (On-Hand + On-Order)",
                line=dict(color=ACCENT_PRIMARY, width=2.2),
                hovertemplate="Date: %{x|%Y-%m-%d}<br>Inv Position: %{y:,.1f} units<extra></extra>",
            )
        )
        fig_traj.add_trace(
            go.Scatter(
                x=sku_traj["date"],
                y=sku_traj["reorder_point"],
                mode="lines",
                name="Reorder Point",
                line=dict(color=SERIES_SECONDARY, width=1.6, dash="dash"),
                hovertemplate="Reorder Point: %{y:,.1f} units<extra></extra>",
            )
        )
        fig_traj.add_trace(
            go.Scatter(
                x=sku_traj["date"],
                y=sku_traj["target_inventory"],
                mode="lines",
                name="Target Inventory",
                line=dict(color=SERIES_LIGHT_TEAL, width=1.4, dash="dot"),
                hovertemplate="Target Inventory: %{y:,.1f} units<extra></extra>",
            )
        )
        style_plotly(
            fig_traj,
            f"90-Day Inventory Simulation — {selected_pair}",
            "Date",
            "Units",
            height=360,
        )
        st.plotly_chart(fig_traj, width="stretch")

    # --------------------------------------------------------------------------
    # SEARCHABLE & FILTERABLE INVENTORY TABLE
    # --------------------------------------------------------------------------
    render_section_header(
        f"Inventory Health & Reorder Table (Snapshot: {latest_date.strftime('%Y-%m-%d')})",
        "Search by Store or Item ID and filter by stock status. Status always pairs color with an explicit text label.",
    )

    f1, f2, f3 = st.columns([1.4, 1.2, 1.0], gap="medium")
    with f1:
        search_query = st.text_input(
            "Search Store or Item ID",
            placeholder="e.g., Store 2, Item 15, or 15",
        ).strip().lower()
    with f2:
        status_filter = st.multiselect(
            "Filter by Stock Status",
            options=["Low Stock", "Near Reorder", "Healthy Stock"],
            default=["Low Stock", "Near Reorder", "Healthy Stock"],
        )
    with f3:
        only_orders = st.checkbox("Only show SKUs needing reorder", value=False)

    table_df = snapshot.copy()
    if status_filter:
        table_df = table_df[table_df["stock_status"].isin(status_filter)]
    if only_orders:
        table_df = table_df[table_df["recommended_order_qty"] > 0]
    if search_query:
        sku_str = (
            "store " + table_df["store"].astype(str) + " item " + table_df["item"].astype(str)
        ).str.lower()
        table_df = table_df[sku_str.str.contains(search_query, regex=False)]

    table_df = table_df.sort_values(
        ["recommended_order_qty", "rop_gap"], ascending=[False, True]
    )

    # Explicit accessible text label alongside status dot
    status_display_map = {
        "Low Stock": "🔴 Low Stock",
        "Near Reorder": "🟡 Near Reorder",
        "Healthy Stock": "🟢 Healthy Stock",
    }
    table_df["Status"] = table_df["stock_status"].map(status_display_map)

    display_cols = [
        "store",
        "item",
        "Status",
        "inventory_after_demand",
        "on_order",
        "inventory_position",
        "safety_stock",
        "reorder_point",
        "target_inventory",
        "recommended_order_qty",
        "arrival_date",
    ]
    display_cols = [c for c in display_cols if c in table_df.columns]
    view_df = table_df[display_cols].rename(
        columns={
            "store": "Store",
            "item": "Item",
            "inventory_after_demand": "On-Hand Inv",
            "on_order": "On Order",
            "inventory_position": "Inv Position",
            "safety_stock": "Safety Stock",
            "reorder_point": "Reorder Point",
            "target_inventory": "Target Inv",
            "recommended_order_qty": "Recommended Order Qty",
            "arrival_date": "Est. Arrival",
        }
    )

    col_cfg = {
        c: st.column_config.NumberColumn(c, format="%.2f")
        for c in view_df.columns
        if c not in ("Store", "Item", "Status", "Est. Arrival")
    }
    if "Est. Arrival" in view_df.columns:
        col_cfg["Est. Arrival"] = st.column_config.DateColumn("Est. Arrival", format="YYYY-MM-DD")

    st.markdown(
        f'<div style="display:flex; gap:10px; flex-wrap:wrap; margin-bottom:10px;">'
        f'{status_badge_html("Low Stock", f": {low_cnt}")}'
        f'{status_badge_html("Near Reorder", f": {near_cnt}")}'
        f'{status_badge_html("Healthy Stock", f": {healthy_cnt}")}'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.dataframe(view_df, width="stretch", hide_index=True, column_config=col_cfg)

    # --------------------------------------------------------------------------
    # RECOMMENDED ORDERS LOG (from recommended_orders.csv)
    # --------------------------------------------------------------------------
    if not recommended_orders.empty:
        rec = recommended_orders.copy()
        rec = rec[
            rec["store"].isin(selected_stores)
            & rec["item"].isin(selected_items)
            & (rec["date"].dt.date >= start_date)
            & (rec["date"].dt.date <= end_date)
        ].sort_values("date", ascending=False)

        with st.expander(f"Full Replenishment Order Schedule ({len(rec):,} triggered orders in window)"):
            st.dataframe(rec.head(200), width="stretch", hide_index=True)
            st.download_button(
                label=f"Download All {len(rec):,} Recommended Orders (CSV)",
                data=rec.to_csv(index=False).encode("utf-8"),
                file_name="recommended_orders_filtered.csv",
                mime="text/csv",
            )

    if overstock_cnt == 0:
        render_info_banner(
            "Overstock Policy Check",
            "0 SKUs exceed Target Inventory on the snapshot date because the replenishment policy caps orders at Target Inventory (Lead-Time Demand + Safety Stock + 7-Day Cycle Stock).",
        )
