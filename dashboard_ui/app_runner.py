"""Main application shell, sidebar navigation, global filters, and page router."""

from __future__ import annotations

import datetime as dt
import pandas as pd
import streamlit as st

from dashboard_ui.components import ICONS, render_empty_state, render_html
from dashboard_ui.data_loader import (
    load_historical_sales,
    load_inventory_simulation,
    load_recommended_orders,
)
from dashboard_ui.pages.explainable_ai import render_explainable_ai
from dashboard_ui.pages.forecasting import render_forecasting
from dashboard_ui.pages.inventory import render_inventory
from dashboard_ui.pages.model_performance import render_model_performance
from dashboard_ui.pages.overview import render_overview
from dashboard_ui.pages.sales_analytics import render_sales_analytics
from dashboard_ui.theme import inject_global_css

PAGES = [
    "Overview",
    "Demand Forecasting",
    "Inventory Management",
    "Sales Analytics",
    "Model Performance",
    "Explainable AI",
]


def _reset_filters(min_d: dt.date, max_d: dt.date) -> None:
    st.session_state["global_date_range"] = (min_d, max_d)
    st.session_state["global_stores"] = []
    st.session_state["global_items"] = []


def run_app() -> None:
    """Configure Streamlit app, render sidebar, apply global filters, and route pages."""
    st.set_page_config(
        page_title="AI Demand Forecasting & Inventory Optimization",
        page_icon="📦",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_global_css()

    # Load primary datasets (cached)
    hist_all = load_historical_sales()
    sim_all = load_inventory_simulation()
    rec_orders = load_recommended_orders()

    if hist_all.empty and sim_all.empty:
        render_empty_state(
            "Project datasets not found",
            "Expected data/raw/train.csv and data/processed/inventory_simulation.csv in the project directory.",
        )
        return

    # Determine unified store, item, and date bounds across datasets
    all_stores_set: set[int] = set()
    all_items_set: set[int] = set()
    date_mins: list[dt.date] = []
    date_maxs: list[dt.date] = []

    if not hist_all.empty:
        all_stores_set.update(hist_all["store"].dropna().astype(int).unique())
        all_items_set.update(hist_all["item"].dropna().astype(int).unique())
        date_mins.append(hist_all["date"].min().date())
        date_maxs.append(hist_all["date"].max().date())

    if not sim_all.empty:
        all_stores_set.update(sim_all["store"].dropna().astype(int).unique())
        all_items_set.update(sim_all["item"].dropna().astype(int).unique())
        date_mins.append(sim_all["date"].min().date())
        date_maxs.append(sim_all["date"].max().date())

    all_stores = sorted(all_stores_set)
    all_items = sorted(all_items_set)
    min_date = min(date_mins) if date_mins else dt.date(2018, 1, 1)
    max_date = max(date_maxs) if date_maxs else dt.date(2018, 3, 31)

    # --------------------------------------------------------------------------
    # SIDEBAR BRANDING & NAVIGATION
    # --------------------------------------------------------------------------
    with st.sidebar:
        render_html(
            f"""
            <div class="brand-box">
                <div class="brand-icon">{ICONS["package"]}</div>
                <div>
                    <div class="brand-title">AI Demand &amp; Inventory</div>
                    <div class="brand-sub">Forecasting &amp; Optimization</div>
                </div>
            </div>
            """
        )

        st.markdown('<div class="sidebar-section-label">Navigation</div>', unsafe_allow_html=True)
        active_page = st.radio(
            "Navigation",
            options=PAGES,
            label_visibility="collapsed",
            key="nav_page",
        )

        st.markdown('<div class="sidebar-section-label">Global Filters</div>', unsafe_allow_html=True)

        if "global_date_range" not in st.session_state:
            st.session_state["global_date_range"] = (min_date, max_date)

        date_val = st.date_input(
            "Date Range",
            min_value=min_date,
            max_value=max_date,
            key="global_date_range",
            help="Actual historical sales span 2013-01-01 to 2017-12-31; XGBoost forecast & simulation span 2018-01-01 to 2018-03-31.",
        )
        if isinstance(date_val, (tuple, list)) and len(date_val) == 2:
            start_date, end_date = date_val[0], date_val[1]
        elif isinstance(date_val, (tuple, list)) and len(date_val) == 1:
            start_date = end_date = date_val[0]
        else:
            start_date, end_date = min_date, max_date

        if start_date > end_date:
            start_date, end_date = end_date, start_date

        picked_stores = st.multiselect(
            "Stores",
            options=all_stores,
            key="global_stores",
            placeholder=f"All Stores ({len(all_stores)})",
            format_func=lambda s: f"Store {s}",
        )
        selected_stores = picked_stores if picked_stores else all_stores

        picked_items = st.multiselect(
            "Items (SKUs)",
            options=all_items,
            key="global_items",
            placeholder=f"All Items ({len(all_items)})",
            format_func=lambda i: f"Item {i}",
        )
        selected_items = picked_items if picked_items else all_items

        st.button(
            "Reset Global Filters",
            on_click=_reset_filters,
            args=(min_date, max_date),
            width="stretch",
        )

        render_html(
            f"""
            <div style="margin-top:14px; padding:10px 12px; border-radius:8px; background:#111921; border:1px solid #1e2a36; font-size:0.76rem; color:#94a3b8;">
                <div style="color:#f1f5f9; font-weight:600; margin-bottom:3px;">Active Scope</div>
                <div>Stores: {len(selected_stores)} / {len(all_stores)}</div>
                <div>Items: {len(selected_items)} / {len(all_items)}</div>
                <div>Window: {start_date} → {end_date}</div>
            </div>
            """
        )

    # --------------------------------------------------------------------------
    # APPLY GLOBAL FILTERS TO DATASETS
    # --------------------------------------------------------------------------
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)

    if not hist_all.empty:
        hist_filtered = hist_all[
            (hist_all["store"].isin(selected_stores))
            & (hist_all["item"].isin(selected_items))
            & (hist_all["date"] >= start_ts)
            & (hist_all["date"] <= end_ts)
        ]
    else:
        hist_filtered = pd.DataFrame()

    if not sim_all.empty:
        sim_filtered = sim_all[
            (sim_all["store"].isin(selected_stores))
            & (sim_all["item"].isin(selected_items))
            & (sim_all["date"] >= start_ts)
            & (sim_all["date"] <= end_ts)
        ]
    else:
        sim_filtered = pd.DataFrame()

    # --------------------------------------------------------------------------
    # PAGE ROUTER
    # --------------------------------------------------------------------------
    if active_page == "Overview":
        render_overview(
            hist_filtered=hist_filtered,
            sim_filtered=sim_filtered,
            hist_all=hist_all,
            selected_stores=selected_stores,
            selected_items=selected_items,
            start_date=start_date,
            end_date=end_date,
        )
    elif active_page == "Demand Forecasting":
        render_forecasting(
            hist_all=hist_all,
            sim_all=sim_all,
            selected_stores=selected_stores,
            selected_items=selected_items,
        )
    elif active_page == "Inventory Management":
        render_inventory(
            sim_filtered=sim_filtered,
            recommended_orders=rec_orders,
            selected_stores=selected_stores,
            selected_items=selected_items,
            start_date=start_date,
            end_date=end_date,
        )
    elif active_page == "Sales Analytics":
        render_sales_analytics(
            hist_filtered=hist_filtered,
            selected_stores=selected_stores,
            selected_items=selected_items,
            start_date=start_date,
            end_date=end_date,
        )
    elif active_page == "Model Performance":
        render_model_performance(
            selected_stores=selected_stores,
            selected_items=selected_items,
        )
    elif active_page == "Explainable AI":
        render_explainable_ai()
