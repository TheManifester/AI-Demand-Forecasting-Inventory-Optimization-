"""Model Performance page."""

from __future__ import annotations

import numpy as np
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
from dashboard_ui.data_loader import (
    check_xgb_model_status,
    compute_validation_baseline_and_optional_xgb,
    extract_notebook_model_metrics,
)
from dashboard_ui.theme import (
    ACCENT_PRIMARY,
    ACCENT_SOFT,
    SERIES_ACTUAL,
    SERIES_BASELINE,
    SERIES_LIGHT_TEAL,
    SERIES_SECONDARY,
    style_plotly,
)


def render_model_performance(
    selected_stores: list[int],
    selected_items: list[int],
) -> None:
    """Render actual model evaluation results, comparisons, and residual diagnostics."""
    render_page_header(
        "Model Performance & Evaluation",
        "Benchmark actual validation metrics (RMSE, MAE, R², MAPE) and inspect prediction error diagnostics.",
        context_pill="Validation Split: 2017-01-01 → 2017-12-31",
    )

    metrics_df = extract_notebook_model_metrics()
    if metrics_df.empty:
        render_empty_state(
            "Model evaluation outputs not found",
            "Could not parse evaluation metrics from notebooks/02 or notebooks/03.",
        )
        return

    pipelines = metrics_df["Pipeline"].unique().tolist()
    selected_pipeline = st.selectbox(
        "Evaluation Experiment",
        options=pipelines,
        index=0,
        help="Production Pipeline (Notebook 03) generated the deployed forecasts and SHAP explanations; Tuning Pipeline (Notebook 02) benchmarked RandomizedSearchCV tuning.",
    )

    pipe_df = metrics_df[metrics_df["Pipeline"] == selected_pipeline].copy()
    best_row = pipe_df.loc[pipe_df["RMSE"].idxmin()]
    baseline_rows = pipe_df[pipe_df["Model"].str.contains("Baseline", case=False)]
    baseline_rmse = float(baseline_rows["RMSE"].iloc[0]) if not baseline_rows.empty else None
    rmse_gain = (
        f"-{((baseline_rmse - float(best_row['RMSE'])) / baseline_rmse * 100):.1f}% vs Baseline"
        if baseline_rmse and baseline_rmse > 0
        else None
    )

    # --------------------------------------------------------------------------
    # METRIC SUMMARY CARDS
    # --------------------------------------------------------------------------
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            "Lowest Validation RMSE",
            f"{best_row['RMSE']:.4f}",
            subtitle=f"Model: {best_row['Model']}",
            icon_name="cpu",
            delta_text=rmse_gain,
        )
    with k2:
        render_kpi_card(
            "Best Validation MAE",
            f"{pipe_df['MAE'].min():.4f}",
            subtitle="Mean Absolute Error (units)",
            icon_name="activity",
        )
    with k3:
        valid_r2 = pipe_df["R2"].dropna()
        r2_str = f"{valid_r2.max():.4f}" if not valid_r2.empty else "--"
        render_kpi_card(
            "Best Validation R²",
            r2_str,
            subtitle="Explained demand variance",
            icon_name="trending",
        )
    with k4:
        valid_mape = pipe_df["MAPE_Pct"].dropna()
        mape_str = f"{valid_mape.min():.2f}%" if not valid_mape.empty else "--"
        render_kpi_card(
            "Best Validation MAPE",
            mape_str,
            subtitle="Mean Absolute Percentage Error",
            icon_name="layers",
        )

    st.markdown('<div style="height: 16px;"></div>', unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # MODEL COMPARISON CHARTS (RMSE & MAE + TRAIN VS VALID)
    # --------------------------------------------------------------------------
    c1, c2 = st.columns(2, gap="medium")

    with c1:
        comp_df = pipe_df.sort_values("RMSE", ascending=True)
        fig_cmp = go.Figure()
        fig_cmp.add_trace(
            go.Bar(
                x=comp_df["Model"],
                y=comp_df["RMSE"],
                name="Validation RMSE",
                marker_color=ACCENT_PRIMARY,
                text=[f"{v:.2f}" for v in comp_df["RMSE"]],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>RMSE: %{y:.4f}<extra></extra>",
            )
        )
        fig_cmp.add_trace(
            go.Bar(
                x=comp_df["Model"],
                y=comp_df["MAE"],
                name="Validation MAE",
                marker_color=SERIES_ACTUAL,
                text=[f"{v:.2f}" for v in comp_df["MAE"]],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>MAE: %{y:.4f}<extra></extra>",
            )
        )
        fig_cmp.update_layout(barmode="group")
        style_plotly(
            fig_cmp,
            "Model Comparison: Validation RMSE vs. MAE (Lower is Better)",
            "Model",
            "Error (Units)",
            height=380,
            hovermode="closest",
        )
        fig_cmp.update_yaxes(range=[0, max(comp_df["RMSE"].max(), comp_df["MAE"].max()) * 1.22])
        st.plotly_chart(fig_cmp, width="stretch")

    with c2:
        gen_df = pipe_df.dropna(subset=["Train_RMSE", "RMSE"])
        if not gen_df.empty:
            fig_gen = go.Figure()
            fig_gen.add_trace(
                go.Bar(
                    x=gen_df["Model"],
                    y=gen_df["Train_RMSE"],
                    name="Train RMSE",
                    marker_color=SERIES_LIGHT_TEAL,
                    text=[f"{v:.2f}" for v in gen_df["Train_RMSE"]],
                    textposition="outside",
                    hovertemplate="<b>%{x}</b><br>Train RMSE: %{y:.4f}<extra></extra>",
                )
            )
            fig_gen.add_trace(
                go.Bar(
                    x=gen_df["Model"],
                    y=gen_df["RMSE"],
                    name="Validation RMSE",
                    marker_color=ACCENT_SOFT,
                    text=[f"{v:.2f}" for v in gen_df["RMSE"]],
                    textposition="outside",
                    hovertemplate="<b>%{x}</b><br>Validation RMSE: %{y:.4f}<extra></extra>",
                )
            )
            fig_gen.update_layout(barmode="group")
            style_plotly(
                fig_gen,
                "Generalization Check: Train vs. Validation RMSE",
                "Model",
                "RMSE (Units)",
                height=380,
                hovermode="closest",
            )
            fig_gen.update_yaxes(range=[0, gen_df["RMSE"].max() * 1.25])
            st.plotly_chart(fig_gen, width="stretch")
        else:
            render_empty_state(
                "Train/Validation split breakdown unavailable",
                "Select a pipeline with recorded training metrics to inspect generalization.",
            )

    # Exact metrics table
    render_section_header(
        "Recorded Evaluation Metrics Table",
        "Exact metrics extracted from notebook evaluation cells (no synthetic values).",
    )
    show_cols = ["Model", "Split", "RMSE", "MAE", "R2", "MAPE_Pct", "Train_RMSE", "Train_MAE", "Train_R2"]
    table_view = pipe_df[show_cols].rename(
        columns={
            "MAPE_Pct": "Valid MAPE (%)",
            "R2": "Valid R²",
            "RMSE": "Valid RMSE",
            "MAE": "Valid MAE",
            "Train_RMSE": "Train RMSE",
            "Train_MAE": "Train MAE",
            "Train_R2": "Train R²",
        }
    )
    st.dataframe(
        table_view,
        width="stretch",
        hide_index=True,
        column_config={
            c: st.column_config.NumberColumn(c, format="%.4f")
            for c in table_view.columns
            if c not in ("Model", "Split")
        },
    )

    render_info_banner(
        "Model Scope Note (XGBoost, LightGBM & Prophet)",
        "XGBoost, LightGBM, XGBoost (OHE), and Tuned XGBoost were evaluated on the 2017 validation split in the project notebooks. "
        "Prophet is documented in README.md as a planned future comparison and has not been trained yet, so no Prophet metrics are displayed.",
    )

    # --------------------------------------------------------------------------
    # ACTUAL VS PREDICTED & ERROR VISUALIZATION ON REAL 2017 VALIDATION DATA
    # --------------------------------------------------------------------------
    render_section_header(
        "Validation Actual vs. Predicted Demand & Error Analysis (2017)",
        "Computed directly on real 2017 validation records for the selected stores and items.",
    )

    xgb_status = check_xgb_model_status()
    val_df, has_xgb = compute_validation_baseline_and_optional_xgb(
        tuple(selected_stores), tuple(selected_items)
    )

    if val_df.empty:
        render_empty_state(
            "No validation records available",
            "Verify data/raw/train.csv exists and includes 2017 validation rows for the selected filters.",
        )
        return

    pred_col = "xgb_pred" if has_xgb else "baseline_pred"
    pred_name = "XGBoost (Live my_model.pkl)" if has_xgb else "Lag-7 Baseline (Actual 7d Prior)"

    if not has_xgb:
        st.caption(
            f"Live XGBoost inference skipped (`models/my_model.pkl` requires `xgboost` installed in Python runtime). "
            f"Showing real 2017 validation Actual vs. {pred_name} residuals computed from train.csv."
        )

    daily_val = (
        val_df.groupby("date", as_index=False)
        .agg(actual=("sales", "sum"), predicted=(pred_col, "sum"))
        .sort_values("date")
    )
    daily_val["error"] = daily_val["actual"] - daily_val["predicted"]

    e_left, e_right = st.columns(2, gap="medium")
    with e_left:
        fig_avp = go.Figure()
        fig_avp.add_trace(
            go.Scatter(
                x=daily_val["date"],
                y=daily_val["actual"],
                mode="lines",
                name="Actual Demand (2017)",
                line=dict(color=SERIES_ACTUAL, width=2),
                hovertemplate="Date: %{x|%Y-%m-%d}<br>Actual: %{y:,.0f}<extra></extra>",
            )
        )
        fig_avp.add_trace(
            go.Scatter(
                x=daily_val["date"],
                y=daily_val["predicted"],
                mode="lines",
                name=pred_name,
                line=dict(color=ACCENT_PRIMARY, width=2),
                hovertemplate=f"Date: %{{x|%Y-%m-%d}}<br>{pred_name}: %{{y:,.1f}}<extra></extra>",
            )
        )
        style_plotly(
            fig_avp,
            f"2017 Validation: Actual vs. {pred_name}",
            "Date",
            "Daily Units",
            height=370,
        )
        st.plotly_chart(fig_avp, width="stretch")

    with e_right:
        row_errors = (val_df["sales"] - val_df[pred_col]).dropna()
        # Trim extreme 0.5% display tails only visually if huge, or plot full clipped histogram
        mean_err = float(row_errors.mean())
        std_err = float(row_errors.std())

        fig_err = go.Figure()
        fig_err.add_trace(
            go.Histogram(
                x=row_errors,
                nbinsx=45,
                marker=dict(color=ACCENT_SOFT, line=dict(color=ACCENT_PRIMARY, width=0.5)),
                hovertemplate="Residual Error: %{x:.1f} units<br>Observations: %{y:,}<extra></extra>",
            )
        )
        fig_err.add_vline(
            x=0,
            line_width=1.8,
            line_dash="dash",
            line_color=SERIES_SECONDARY,
            annotation_text="Zero Error",
            annotation_position="top right",
            annotation_font=dict(size=11, color=SERIES_SECONDARY),
        )
        style_plotly(
            fig_err,
            f"Prediction Residual Distribution (Mean={mean_err:.2f}, SD={std_err:.2f})",
            "Prediction Error (Actual - Predicted Units)",
            "Frequency (Store-Item-Days)",
            height=370,
            show_legend=False,
            hovermode="closest",
        )
        st.plotly_chart(fig_err, width="stretch")
