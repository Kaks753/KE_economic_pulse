"""
Shared chart configuration, dark layout, and responsive column utilities.
Now uses design tokens for consistent theming.
"""

from __future__ import annotations

import streamlit as st
from typing import Optional, Dict, Any

from src.design.tokens import (
    DARK_TOKENS,
    LIGHT_TOKENS,
    get_categorical_palette,
    get_sequential_palette,
    get_status_color,
    inject_theme_css,
)

PLOTLY_CONFIG = {
    "displayModeBar": True,
    "modeBarButtonsToAdd": ["drawline", "eraseshape"],
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
    "displaylogo": False,
    "toImageButtonOptions": {
        "format": "png",
        "filename": "kenya_economic_pulse",
        "height": 600,
        "width": 900,
    },
}


def _get_theme_tokens(is_dark: bool = True):
    """Get token set for current theme."""
    return DARK_TOKENS if is_dark else LIGHT_TOKENS


def dark_layout(
    title: str = "",
    height: int = 400,
    xtitle: str = "",
    ytitle: str = "",
    use_legend: bool = True,
    margin: Optional[Dict[str, Any]] = None,
    is_dark: bool = True,
) -> Dict[str, Any]:
    """Generate Plotly layout dict using design tokens."""
    tokens = _get_theme_tokens(is_dark)
    c = tokens.colors

    layout = {
        "title": (
            {"text": title, "font": {"color": c.text_primary, "size": 16}}
            if title else None
        ),
        "plot_bgcolor": c.bg_primary,
        "paper_bgcolor": c.bg_primary,
        "font": {"color": c.text_primary, "family": tokens.typography.font_family},
        "height": height,
        "hovermode": "x unified",
        "xaxis": {"gridcolor": c.border_default, "title": xtitle or "", "color": c.text_secondary},
        "yaxis": {"gridcolor": c.border_default, "title": ytitle or "", "color": c.text_secondary},
        "margin": margin or {"l": 40, "r": 20, "t": 50, "b": 40},
    }
    if use_legend:
        layout["legend"] = {
            "bgcolor": c.bg_card,
            "font": {"color": c.text_primary},
            "bordercolor": c.border_subtle,
            "borderwidth": 1,
        }
    return {k: v for k, v in layout.items() if v is not None}


def light_layout(
    title: str = "",
    height: int = 400,
    xtitle: str = "",
    ytitle: str = "",
    use_legend: bool = True,
    margin: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Light theme layout (alias for dark_layout with is_dark=False)."""
    return dark_layout(title, height, xtitle, ytitle, use_legend, margin, is_dark=False)


def get_layout(theme: str = "dark", **kwargs) -> Dict[str, Any]:
    """Get layout for theme ('dark' or 'light')."""
    return dark_layout(**kwargs, is_dark=(theme == "dark"))


def responsive_columns(count: int, min_cols: int = 2) -> list:
    """Create responsive Streamlit columns."""
    cols = min(count, 6)
    if cols < min_cols:
        cols = min_cols
    return st.columns(cols)


def kpi_card(
    col,
    label: str,
    value: str,
    color: str,
    subtitle: str = "",
    is_dark: bool = True,
):
    """Render a KPI card using design tokens."""
    tokens = _get_theme_tokens(is_dark)
    c = tokens.colors

    col.markdown(
        f"""
    <div style='
        background:{c.bg_card};
        padding:{tokens.spacing.md};
        border-radius:{tokens.border_radius.lg};
        border-top:3px solid {color};
        text-align:center;
        min-height:90px;
        box-shadow:{tokens.shadows.sm};
        transition:box-shadow {tokens.transitions.fast};
    '>
        <div style='
            color:{c.text_muted};
            font-size:{tokens.typography.xs};
            font-weight:{tokens.typography.weight_medium};
            margin-bottom:{tokens.spacing.xs};
            text-transform:uppercase;
            letter-spacing:0.05em;
        '>{label}</div>
        <div style='
            color:{color};
            font-size:{tokens.typography.xl};
            font-weight:{tokens.typography.weight_bold};
            line-height:{tokens.typography.line_height_tight};
        '>{value}</div>
        {f"<div style='color:{c.text_muted}; font-size:{tokens.typography.xs}'>{subtitle}</div>" if subtitle else ""}
    </div>
    """,
        unsafe_allow_html=True,
    )


def get_categorical_colors(n: int, is_dark: bool = True) -> list[str]:
    """Get n categorical colors for charts."""
    return get_categorical_palette(n, "dark" if is_dark else "light")


def get_sequential_colors(name: str, is_dark: bool = True) -> list[str]:
    """Get sequential color scale for choropleths."""
    return get_sequential_palette(name, "dark" if is_dark else "light")


def get_status_color(status: str, is_dark: bool = True) -> str:
    """Get semantic status color (success/warning/danger/info)."""
    return get_status_color(status, "dark" if is_dark else "light")


# Re-export inject_theme_css from design tokens for convenience
__all__ = [
    "PLOTLY_CONFIG",
    "dark_layout",
    "light_layout",
    "get_layout",
    "responsive_columns",
    "kpi_card",
    "get_categorical_colors",
    "get_sequential_colors",
    "get_status_color",
    "inject_theme_css",
]