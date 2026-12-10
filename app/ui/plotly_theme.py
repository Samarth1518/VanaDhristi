"""Shared forest-themed Plotly styling and activity chart helpers."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.analytics import hourly_activity

FOREST_PALETTE = [
    "#3E7C54",  # fern
    "#E0A030",  # amber
    "#8B5E3C",  # bark
    "#7FB069",  # leaf
    "#1F4D36",  # moss
    "#D9822B",  # ember
    "#2F6B84",  # stream blue
    "#5E8C61",  # sage
    "#B5473A",  # clay red
    "#4B3B2B",  # dark bark
]


def apply_forest_layout(fig: go.Figure) -> go.Figure:
    """Apply transparent forest styling and Inter typography to any Plotly figure."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.45)",
        font=dict(family="Inter, sans-serif", color="#14261C"),
        title_font=dict(family="Fraunces, Georgia, serif", color="#0B1F17", size=17),
        colorway=FOREST_PALETTE,
        margin=dict(l=28, r=24, t=52, b=36),
        legend=dict(bgcolor="rgba(255,255,255,0.65)", bordercolor="rgba(62,124,84,0.2)", borderwidth=1),
    )
    fig.update_xaxes(gridcolor="rgba(62,124,84,0.12)", zerolinecolor="rgba(62,124,84,0.2)")
    fig.update_yaxes(gridcolor="rgba(62,124,84,0.12)", zerolinecolor="rgba(62,124,84,0.2)")
    return fig


def build_forest_polar_clock(events: pd.DataFrame) -> go.Figure:
    """Create a 24-hour polar clock chart in the forest palette with night hours shaded."""
    hourly = hourly_activity(events)
    if hourly.empty:
        fig = go.Figure()
        fig.update_layout(title="24-Hour Activity Clock (No timestamped detections)")
        return apply_forest_layout(fig)

    hourly = hourly.copy()
    hourly["theta"] = hourly["hour"] * 15.0
    max_r = max(1, int(hourly["events"].max()))

    fig = px.line_polar(
        hourly,
        r="events",
        theta="theta",
        color="species",
        line_close=True,
        color_discrete_sequence=FOREST_PALETTE,
        title="24-Hour Diel Activity Clock (Night 20:00–05:00 Shaded)",
    )
    fig.update_traces(fill="toself", opacity=0.28)

    # Shade night hours (20:00 -> 05:00 = 300 deg -> 75 deg clockwise from top)
    fig.add_trace(
        go.Barpolar(
            r=[max_r * 1.15] * 9,
            theta=[h * 15.0 for h in [20, 21, 22, 23, 0, 1, 2, 3, 4]],
            width=[15.0] * 9,
            marker_color="rgba(11, 31, 23, 0.14)",
            marker_line_width=0,
            name="Night window",
            hoverinfo="skip",
        )
    )

    fig.update_layout(
        polar=dict(
            bgcolor="rgba(246, 243, 234, 0.7)",
            angularaxis=dict(
                tickmode="array",
                tickvals=[h * 15 for h in range(0, 24, 3)],
                ticktext=[f"{h:02d}:00" for h in range(0, 24, 3)],
                direction="clockwise",
                rotation=90,
                gridcolor="rgba(62,124,84,0.2)",
            ),
            radialaxis=dict(gridcolor="rgba(62,124,84,0.18)"),
        )
    )
    return apply_forest_layout(fig)
