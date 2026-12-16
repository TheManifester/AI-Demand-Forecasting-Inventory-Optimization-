"""Design tokens, dark SaaS theme CSS, and unified Plotly chart styling."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# COLOR & DESIGN TOKENS
# ==============================================================================
# Clean dark slate theme with a single primary teal accent (#14b8a6).
# Red, amber, and green are reserved EXCLUSIVELY for inventory stock status.

BG_PRIMARY = "#0b1116"
BG_SURFACE = "#111921"
BG_ELEVATED = "#16212b"
BG_SIDEBAR = "#0e151c"
BORDER_SUBTLE = "#1e2a36"
BORDER_STRONG = "#2a3947"

TEXT_PRIMARY = "#f1f5f9"
TEXT_SECONDARY = "#94a3b8"
TEXT_MUTED = "#64748b"

ACCENT_PRIMARY = "#14b8a6"     # Teal 500
ACCENT_BRIGHT = "#2dd4bf"      # Teal 400
ACCENT_SOFT = "#0d9488"        # Teal 600
ACCENT_MUTED = "#5eead4"       # Teal 300
ACCENT_TINT = "rgba(20, 184, 166, 0.14)"

# Neutral / monochromatic palette for non-status data series
SERIES_ACTUAL = "#94a3b8"      # Slate 400
SERIES_FORECAST = "#14b8a6"    # Teal 500
SERIES_SECONDARY = "#cbd5e1"   # Slate 300
SERIES_BASELINE = "#64748b"    # Slate 500
SERIES_LIGHT_TEAL = "#5eead4"  # Teal 300
SERIES_DEEP_TEAL = "#0f766e"   # Teal 700

# Strictly reserved for inventory stock status ONLY (always paired with text labels)
STOCK_STATUS = {
    "Low Stock": {
        "color": "#ef4444",
        "bg": "rgba(239, 68, 68, 0.14)",
        "border": "rgba(239, 68, 68, 0.35)",
        "label": "Low Stock",
    },
    "Near Reorder": {
        "color": "#f59e0b",
        "bg": "rgba(245, 158, 11, 0.14)",
        "border": "rgba(245, 158, 11, 0.35)",
        "label": "Near Reorder",
    },
    "Healthy Stock": {
        "color": "#10b981",
        "bg": "rgba(16, 185, 129, 0.14)",
        "border": "rgba(16, 185, 129, 0.35)",
        "label": "Healthy Stock",
    },
}

GRID_COLOR = "rgba(148, 163, 184, 0.10)"
ZERO_LINE_COLOR = "rgba(148, 163, 184, 0.18)"


def inject_global_css() -> None:
    """Inject consistent dark SaaS CSS across all pages."""
    css_block = f"""
        <style>
            /* Root & Page Container */
            .stApp {{
                background-color: {BG_PRIMARY};
                color: {TEXT_PRIMARY};
                font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            }}
            .block-container {{
                padding-top: 1.75rem;
                padding-bottom: 2.5rem;
                padding-left: 2.25rem;
                padding-right: 2.25rem;
                max-width: 1440px;
            }}

            /* Hide default Streamlit footer & menu chrome while preserving sidebar toggle */
            #MainMenu {{ visibility: hidden; }}
            footer {{ visibility: hidden; }}
            header[data-testid="stHeader"] {{
                background: rgba(11, 17, 22, 0.72);
                backdrop-filter: blur(8px);
                border-bottom: 1px solid {BORDER_SUBTLE};
            }}

            /* Sidebar */
            section[data-testid="stSidebar"] {{
                background-color: {BG_SIDEBAR};
                border-right: 1px solid {BORDER_SUBTLE};
            }}
            section[data-testid="stSidebar"] .block-container {{
                padding-top: 1.25rem;
                padding-left: 1rem;
                padding-right: 1rem;
            }}

            /* Sidebar Radio Navigation as Clean SaaS Nav Pills */
            section[data-testid="stSidebar"] div[role="radiogroup"] {{
                gap: 4px;
            }}
            section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
                background-color: transparent;
                border: 1px solid transparent;
                border-radius: 8px;
                padding: 8px 12px;
                margin: 0;
                transition: background-color 0.15s ease, border-color 0.15s ease;
            }}
            section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
                background-color: {BG_ELEVATED};
                border-color: {BORDER_SUBTLE};
            }}
            section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"],
            section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
                background-color: {ACCENT_TINT};
                border-color: rgba(20, 184, 166, 0.35);
            }}
            section[data-testid="stSidebar"] div[role="radiogroup"] > label p {{
                font-size: 0.88rem;
                font-weight: 500;
                color: {TEXT_PRIMARY};
            }}

            /* Headings & Typography */
            h1, h2, h3, h4 {{
                color: {TEXT_PRIMARY};
                letter-spacing: -0.015em;
            }}

            /* Equal-height responsive columns */
            div[data-testid="stHorizontalBlock"] {{
                align-items: stretch;
            }}

            /* Reusable Card Surface */
            .saas-card {{
                background-color: {BG_SURFACE};
                border: 1px solid {BORDER_SUBTLE};
                border-radius: 12px;
                padding: 18px 20px;
                margin-bottom: 16px;
                box-sizing: border-box;
                width: 100%;
                overflow: hidden;
                overflow-wrap: anywhere;
            }}

            /* KPI Cards */
            .kpi-card {{
                background-color: {BG_SURFACE};
                border: 1px solid {BORDER_SUBTLE};
                border-radius: 12px;
                padding: 16px 18px;
                min-height: 148px;
                width: 100%;
                box-sizing: border-box;
                display: flex;
                flex-direction: column;
                justify-content: space-between;
                gap: 10px;
                overflow: hidden;
                transition: border-color 0.15s ease;
            }}
            .kpi-card:hover {{
                border-color: {BORDER_STRONG};
            }}
            .kpi-header {{
                display: flex;
                align-items: flex-start;
                justify-content: space-between;
                gap: 10px;
                min-width: 0;
            }}
            .kpi-label {{
                font-size: 0.76rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                color: {TEXT_SECONDARY};
                line-height: 1.35;
                min-width: 0;
                overflow-wrap: anywhere;
            }}
            .kpi-icon {{
                width: 30px;
                height: 30px;
                border-radius: 8px;
                background-color: {ACCENT_TINT};
                border: 1px solid rgba(20, 184, 166, 0.25);
                color: {ACCENT_BRIGHT};
                display: inline-flex;
                align-items: center;
                justify-content: center;
                flex-shrink: 0;
            }}
            .kpi-value {{
                font-size: clamp(1.28rem, 1.8vw, 1.62rem);
                font-weight: 700;
                color: {TEXT_PRIMARY};
                font-variant-numeric: tabular-nums;
                line-height: 1.2;
                margin: 0;
                overflow-wrap: anywhere;
            }}
            .kpi-footer {{
                display: flex;
                align-items: center;
                gap: 6px 8px;
                flex-wrap: wrap;
                font-size: 0.77rem;
                line-height: 1.38;
                color: {TEXT_MUTED};
                min-width: 0;
            }}
            .kpi-sub {{
                color: {TEXT_MUTED};
                font-size: 0.77rem;
                line-height: 1.38;
                overflow-wrap: anywhere;
            }}
            .kpi-delta {{
                display: inline-flex;
                align-items: center;
                font-size: 0.74rem;
                font-weight: 600;
                padding: 2px 8px;
                border-radius: 999px;
                background-color: {ACCENT_TINT};
                color: {ACCENT_BRIGHT};
                font-variant-numeric: tabular-nums;
                line-height: 1.3;
                max-width: 100%;
                white-space: nowrap;
            }}

            /* Stock Status Badges (Red/Amber/Green ONLY for stock status, ALWAYS with text label) */
            .status-badge {{
                display: inline-flex;
                align-items: center;
                gap: 6px;
                padding: 3px 10px;
                border-radius: 999px;
                font-size: 0.76rem;
                font-weight: 600;
                line-height: 1.3;
                white-space: nowrap;
            }}
            .status-dot {{
                width: 7px;
                height: 7px;
                border-radius: 50%;
                display: inline-block;
            }}

            /* Page Header */
            .page-header {{
                display: flex;
                align-items: flex-end;
                justify-content: space-between;
                flex-wrap: wrap;
                gap: 12px;
                padding-bottom: 14px;
                margin-bottom: 20px;
                border-bottom: 1px solid {BORDER_SUBTLE};
            }}
            .page-title {{
                font-size: 1.55rem;
                font-weight: 700;
                color: {TEXT_PRIMARY};
                margin: 0;
                line-height: 1.25;
            }}
            .page-subtitle {{
                font-size: 0.88rem;
                color: {TEXT_SECONDARY};
                margin: 4px 0 0 0;
            }}
            .context-pill {{
                display: inline-flex;
                align-items: center;
                gap: 6px;
                padding: 5px 12px;
                border-radius: 999px;
                font-size: 0.78rem;
                font-weight: 500;
                color: {TEXT_SECONDARY};
                background-color: {BG_SURFACE};
                border: 1px solid {BORDER_SUBTLE};
            }}

            /* Section Header */
            .section-heading {{
                font-size: 1.02rem;
                font-weight: 600;
                color: {TEXT_PRIMARY};
                margin: 4px 0 2px 0;
            }}
            .section-caption {{
                font-size: 0.82rem;
                color: {TEXT_SECONDARY};
                margin: 0 0 12px 0;
            }}

            /* Sidebar Brand */
            .brand-box {{
                display: flex;
                align-items: center;
                gap: 11px;
                padding: 10px 12px;
                background-color: {BG_SURFACE};
                border: 1px solid {BORDER_SUBTLE};
                border-radius: 10px;
                margin-bottom: 14px;
            }}
            .brand-icon {{
                width: 34px;
                height: 34px;
                border-radius: 8px;
                background-color: {ACCENT_TINT};
                border: 1px solid rgba(20, 184, 166, 0.35);
                color: {ACCENT_BRIGHT};
                display: flex;
                align-items: center;
                justify-content: center;
                flex-shrink: 0;
            }}
            .brand-title {{
                font-size: 0.90rem;
                font-weight: 700;
                color: {TEXT_PRIMARY};
                line-height: 1.2;
            }}
            .brand-sub {{
                font-size: 0.72rem;
                color: {TEXT_SECONDARY};
                margin-top: 2px;
            }}
            .sidebar-section-label {{
                font-size: 0.70rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                color: {TEXT_MUTED};
                margin: 12px 0 6px 2px;
            }}

            /* Buttons & Inputs */
            .stButton > button, .stDownloadButton > button {{
                border-radius: 8px;
                border: 1px solid {BORDER_STRONG};
                background-color: {BG_SURFACE};
                color: {TEXT_PRIMARY};
                font-weight: 500;
                font-size: 0.84rem;
                transition: border-color 0.15s ease, background-color 0.15s ease;
            }}
            .stButton > button:hover, .stDownloadButton > button:hover {{
                border-color: {ACCENT_PRIMARY};
                background-color: {BG_ELEVATED};
                color: {TEXT_PRIMARY};
            }}

            /* Tabs */
            .stTabs [data-baseweb="tab-list"] {{
                gap: 8px;
                border-bottom: 1px solid {BORDER_SUBTLE};
            }}
            .stTabs [data-baseweb="tab"] {{
                border-radius: 8px 8px 0 0;
                padding: 8px 16px;
                font-size: 0.86rem;
                font-weight: 500;
                color: {TEXT_SECONDARY};
            }}
            .stTabs [aria-selected="true"] {{
                color: {ACCENT_BRIGHT} !important;
                border-bottom-color: {ACCENT_PRIMARY} !important;
            }}

            /* DataFrames */
            div[data-testid="stDataFrame"] {{
                border: 1px solid {BORDER_SUBTLE};
                border-radius: 10px;
                overflow: hidden;
            }}

            /* SHAP Light Frame inside Dark Surface */
            .shap-frame {{
                background-color: #f8fafc;
                border: 1px solid {BORDER_STRONG};
                border-radius: 10px;
                padding: 12px;
                margin-bottom: 8px;
            }}
        </style>
    """
    st.markdown("\n".join(line.strip() for line in css_block.splitlines() if line.strip()), unsafe_allow_html=True)


def style_plotly(
    fig: go.Figure,
    title: str,
    x_title: str,
    y_title: str,
    height: int = 380,
    show_legend: bool = True,
    hovermode: str = "x unified",
) -> go.Figure:
    """Apply consistent enterprise dark SaaS styling to every Plotly chart."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=15, color=TEXT_PRIMARY, family="Inter, Segoe UI, sans-serif"),
            x=0.0,
            xanchor="left",
            y=0.96,
        ),
        xaxis_title=x_title,
        yaxis_title=y_title,
        height=height,
        hovermode=hovermode,
        showlegend=show_legend,
        paper_bgcolor=BG_SURFACE,
        plot_bgcolor=BG_SURFACE,
        font=dict(color=TEXT_SECONDARY, size=12, family="Inter, Segoe UI, sans-serif"),
        margin=dict(l=54, r=22, t=64, b=48),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color=TEXT_SECONDARY),
        ),
        hoverlabel=dict(
            bgcolor=BG_ELEVATED,
            bordercolor=BORDER_STRONG,
            font=dict(color=TEXT_PRIMARY, size=12),
        ),
    )
    fig.update_xaxes(
        gridcolor=GRID_COLOR,
        zerolinecolor=ZERO_LINE_COLOR,
        linecolor=BORDER_SUBTLE,
        tickfont=dict(color=TEXT_SECONDARY, size=11),
        title_font=dict(color=TEXT_SECONDARY, size=12),
    )
    fig.update_yaxes(
        gridcolor=GRID_COLOR,
        zerolinecolor=ZERO_LINE_COLOR,
        linecolor=BORDER_SUBTLE,
        tickfont=dict(color=TEXT_SECONDARY, size=11),
        title_font=dict(color=TEXT_SECONDARY, size=12),
    )
    return fig
