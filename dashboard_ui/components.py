"""Reusable SaaS UI components: KPI cards, stock status badges, headers, and empty states."""

from __future__ import annotations

import base64
import html
import streamlit as st

from dashboard_ui.theme import (
    ACCENT_BRIGHT,
    ACCENT_TINT,
    BG_SURFACE,
    BORDER_SUBTLE,
    STOCK_STATUS,
    TEXT_MUTED,
    TEXT_SECONDARY,
)

# Clean crisp SVG icons (16x16) for KPI cards and sidebar branding
ICONS: dict[str, str] = {
    "store": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/></svg>',
    "package": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M16.5 9.4l-9-5.19"/><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/><polyline points="3.27 6.96 12 12.01 20.73 6.96"/><line x1="12" y1="22.08" x2="12" y2="12"/></svg>',
    "trending": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/></svg>',
    "layers": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "activity": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "alert": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    "check": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>',
    "cpu": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2" ry="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/></svg>',
}


def render_html(markup: str) -> None:
    """
    Render HTML safely via st.markdown without CommonMark code-block issues.
    Strips leading indentation and blank lines so indented HTML is never
    misinterpreted as a <pre><code> block.
    """
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str, context_pill: str | None = None) -> None:
    """Render consistent top page header with optional filter context pill."""
    pill_html = (
        f'<span class="context-pill">{html.escape(context_pill)}</span>'
        if context_pill
        else ""
    )
    render_html(
        f"""
        <div class="page-header">
            <div>
                <h1 class="page-title">{html.escape(title)}</h1>
                <p class="page-subtitle">{html.escape(subtitle)}</p>
            </div>
            {pill_html}
        </div>
        """
    )


def render_section_header(title: str, caption: str | None = None) -> None:
    """Render clean section title and short explanatory caption."""
    cap_html = f'<p class="section-caption">{html.escape(caption)}</p>' if caption else ""
    render_html(
        f"""
        <div style="margin-top: 8px;">
            <div class="section-heading">{html.escape(title)}</div>
            {cap_html}
        </div>
        """
    )


def status_badge_html(status: str, suffix: str = "") -> str:
    """Return HTML badge for inventory stock status (always pairs color with text label)."""
    cfg = STOCK_STATUS.get(
        status,
        {
            "color": TEXT_SECONDARY,
            "bg": "rgba(148, 163, 184, 0.14)",
            "border": "rgba(148, 163, 184, 0.35)",
            "label": status,
        },
    )
    label_text = f"{cfg['label']}{suffix}"
    return (
        f'<span class="status-badge" style="color:{cfg["color"]}; '
        f'background:{cfg["bg"]}; border:1px solid {cfg["border"]};">'
        f'<span class="status-dot" style="background:{cfg["color"]};"></span>'
        f"{html.escape(label_text)}"
        f"</span>"
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    icon_name: str = "activity",
    delta_text: str | None = None,
    stock_status: str | None = None,
) -> None:
    """
    Render a SaaS-style KPI card.
    - `stock_status`: if provided ("Low Stock" / "Near Reorder" / "Healthy Stock"), renders
      an explicit text-labeled status badge and uses stock color ONLY for that status icon/badge.
    - `delta_text`: only shown when calculated from real data (never hardcoded).
    """
    icon_svg = ICONS.get(icon_name, ICONS["activity"])

    if stock_status and stock_status in STOCK_STATUS:
        sc = STOCK_STATUS[stock_status]
        icon_style = f"background:{sc['bg']}; border-color:{sc['border']}; color:{sc['color']};"
        badge = status_badge_html(stock_status)
    else:
        icon_style = f"background:{ACCENT_TINT}; border-color:rgba(20,184,166,0.28); color:{ACCENT_BRIGHT};"
        badge = ""

    delta_html = (
        f'<span class="kpi-delta">{html.escape(delta_text)}</span>'
        if delta_text
        else ""
    )
    sub_html = f'<span class="kpi-sub">{html.escape(subtitle)}</span>' if subtitle else ""
    footer_content = "".join(part for part in (badge, delta_html, sub_html) if part)

    card_html = (
        f'<div class="kpi-card">'
        f'<div class="kpi-header">'
        f'<span class="kpi-label">{html.escape(label)}</span>'
        f'<span class="kpi-icon" style="{icon_style}">{icon_svg}</span>'
        f"</div>"
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'<div class="kpi-footer">{footer_content}</div>'
        f"</div>"
    )
    render_html(card_html)


def render_empty_state(title: str, message: str) -> None:
    """Graceful empty/missing-data state card."""
    render_html(
        f"""
        <div class="saas-card" style="text-align:center; padding: 32px 24px;">
            <div style="font-size: 1rem; font-weight: 600; color: #f1f5f9; margin-bottom: 6px;">
                {html.escape(title)}
            </div>
            <div style="font-size: 0.86rem; color: {TEXT_MUTED}; max-width: 560px; margin: 0 auto;">
                {html.escape(message)}
            </div>
        </div>
        """
    )


def render_info_banner(title: str, body: str) -> None:
    """Render a subtle teal-accented informational card."""
    render_html(
        f"""
        <div style="background:{BG_SURFACE}; border:1px solid {BORDER_SUBTLE}; border-left:3px solid #14b8a6; border-radius:10px; padding:14px 18px; margin-bottom:16px;">
            <div style="font-size:0.88rem; font-weight:600; color:#f1f5f9; margin-bottom:4px;">
                {html.escape(title)}
            </div>
            <div style="font-size:0.83rem; color:{TEXT_SECONDARY}; line-height:1.5;">
                {html.escape(body)}
            </div>
        </div>
        """
    )


def render_shap_frame(img_bytes: bytes, caption: str) -> None:
    """Render a SHAP matplotlib PNG inside a properly wrapped light canvas frame."""
    b64 = base64.b64encode(img_bytes).decode("ascii")
    render_html(
        f"""
        <div class="shap-frame">
            <img src="data:image/png;base64,{b64}" alt="{html.escape(caption)}" style="width:100%; height:auto; display:block; border-radius:6px;" />
        </div>
        <div style="font-size:0.78rem; color:{TEXT_SECONDARY}; margin: 4px 0 12px 2px;">
            {html.escape(caption)}
        </div>
        """
    )
