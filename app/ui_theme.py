"""Shared styling, color palette, and chart helpers for the Streamlit dashboard."""

from __future__ import annotations

import matplotlib.pyplot as plt
import streamlit as st

LIGHT_PALETTE = {
    "navy": "#0F172A",
    "primary": "#1D4ED8",
    "teal": "#0D9488",
    "amber": "#D97706",
    "red": "#DC2626",
    "slate": "#64748B",
    "border": "#E2E8F0",
    "background": "#F8FAFC",
    "surface": "#FFFFFF",
    "chart_edge": "#FFFFFF",
    "grid": "#CBD5E1",
}

DARK_PALETTE = {
    "navy": "#E2E8F0",
    "primary": "#60A5FA",
    "teal": "#2DD4BF",
    "amber": "#FBBF24",
    "red": "#F87171",
    "slate": "#94A3B8",
    "border": "#334155",
    "background": "#0B1220",
    "surface": "#111C2E",
    "chart_edge": "#1E293B",
    "grid": "#334155",
}

def get_palette() -> dict[str, str]:
    """Return chart colors matching the active Streamlit appearance."""
    return DARK_PALETTE if st.context.theme.type == "dark" else LIGHT_PALETTE


def style_axes(ax: plt.Axes, grid_axis: str | None = "y") -> None:
    """Apply consistent, minimalist chart styling to a Matplotlib Axes."""
    palette = get_palette()
    ax.figure.patch.set_facecolor(palette["background"])
    ax.set_facecolor(palette["surface"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(palette["border"])
    ax.spines["bottom"].set_color(palette["border"])
    ax.tick_params(colors=palette["navy"], labelsize=9)
    ax.xaxis.label.set_color(palette["navy"])
    ax.yaxis.label.set_color(palette["navy"])
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.35, color=palette["grid"])
    ax.set_axisbelow(True)
    legend = ax.get_legend()
    if legend:
        for text in legend.get_texts():
            text.set_color(palette["navy"])


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent page header with subtitle."""
    st.title(title)
    st.caption(subtitle)
