"""Interactive Plotly and static Matplotlib/Seaborn visualizations with consistent BI styling."""

from __future__ import annotations

import io
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

from src.feature_engineering import WEEKDAY_ORDER

PALETTE = {
    "primary": "#1D4ED8",
    "secondary": "#0EA5E9",
    "teal": "#0F766E",
    "slate": "#475569",
    "amber": "#D97706",
    "muted": "#94A3B8",
    "categorical": ["#1D4ED8", "#0EA5E9", "#0F766E", "#475569", "#6366F1", "#D97706"],
}


def apply_plotly_theme(fig: go.Figure, theme: str = "light", height: int = 380) -> go.Figure:
    """Apply consistent enterprise styling for light or dark mode."""
    is_dark = theme == "dark"
    template = "plotly_dark" if is_dark else "plotly_white"
    bg = "#0F172A" if is_dark else "#FFFFFF"
    grid_color = "rgba(148, 163, 184, 0.18)" if is_dark else "rgba(148, 163, 184, 0.25)"
    font_color = "#E2E8F0" if is_dark else "#1E293B"

    fig.update_layout(
        template=template,
        height=height,
        paper_bgcolor=bg,
        plot_bgcolor=bg,
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=font_color),
        margin=dict(l=40, r=24, t=72, b=52),
        title=dict(font=dict(size=15, color=font_color), y=0.96),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor=grid_color, zeroline=False)
    fig.update_yaxes(gridcolor=grid_color, zeroline=False)
    return fig


def plot_daily_trips_trend(daily_df: pd.DataFrame, theme: str = "light") -> go.Figure:
    fig = px.line(
        daily_df,
        x="pickup_date",
        y="trip_count",
        markers=True,
        title="Daily Trip Volume Trend",
        labels={"pickup_date": "Pickup Date", "trip_count": "Trips"},
    )
    fig.update_traces(line_color=PALETTE["primary"], line_width=2.5, marker=dict(size=5))
    return apply_plotly_theme(fig, theme)


def plot_daily_revenue_trend(daily_df: pd.DataFrame, theme: str = "light") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=daily_df["pickup_date"],
            y=daily_df["fare_revenue"],
            mode="lines+markers",
            name="Metered Fare Revenue ($)",
            line=dict(color=PALETTE["primary"], width=2.5),
            marker=dict(size=5),
        )
    )
    if "total_collected" in daily_df.columns and (daily_df["total_collected"] != daily_df["fare_revenue"]).any():
        fig.add_trace(
            go.Scatter(
                x=daily_df["pickup_date"],
                y=daily_df["total_collected"],
                mode="lines",
                name="Total Collected incl. Tips/Taxes/Tolls ($)",
                line=dict(color=PALETTE["secondary"], width=2, dash="dot"),
            )
        )
    fig.update_layout(title="Daily Fare Revenue vs. Total Collected Amount", xaxis_title="Pickup Date", yaxis_title="Amount ($)")
    return apply_plotly_theme(fig, theme)


def plot_hourly_demand(hourly_df: pd.DataFrame, theme: str = "light") -> go.Figure:
    fig = px.bar(
        hourly_df,
        x="pickup_hour",
        y="trip_count",
        title="Trips by Pickup Hour (0–23)",
        labels={"pickup_hour": "Hour of Day", "trip_count": "Number of Trips"},
        color_discrete_sequence=[PALETTE["primary"]],
    )
    fig.update_xaxes(dtick=1)
    return apply_plotly_theme(fig, theme)


def plot_hourly_revenue(hourly_df: pd.DataFrame, theme: str = "light") -> go.Figure:
    fig = px.bar(
        hourly_df,
        x="pickup_hour",
        y="fare_revenue",
        title="Metered Fare Revenue by Hour ($)",
        labels={"pickup_hour": "Hour of Day", "fare_revenue": "Fare Revenue ($)"},
        color_discrete_sequence=[PALETTE["secondary"]],
    )
    fig.update_xaxes(dtick=1)
    return apply_plotly_theme(fig, theme)


def plot_weekday_metric(weekday_df: pd.DataFrame, y_col: str, title: str, y_label: str, theme: str = "light") -> go.Figure:
    fig = px.bar(
        weekday_df,
        x="pickup_weekday",
        y=y_col,
        title=title,
        labels={"pickup_weekday": "Day of Week", y_col: y_label},
        color_discrete_sequence=[PALETTE["primary"]],
    )
    return apply_plotly_theme(fig, theme)


def plot_monthly_demand(monthly_df: pd.DataFrame, theme: str = "light") -> go.Figure:
    fig = px.bar(
        monthly_df,
        x="pickup_month",
        y="trip_count",
        title="Trips by Month",
        labels={"pickup_month": "Month", "trip_count": "Number of Trips"},
        color_discrete_sequence=[PALETTE["teal"]],
    )
    return apply_plotly_theme(fig, theme)


def plot_weekend_comparison(wknd_df: pd.DataFrame, theme: str = "light") -> go.Figure:
    fig = px.bar(
        wknd_df,
        x="is_weekend",
        y="trip_count",
        color="is_weekend",
        title="Weekday vs. Weekend Trip Demand",
        labels={"is_weekend": "Segment", "trip_count": "Number of Trips"},
        color_discrete_map={"Weekday": PALETTE["primary"], "Weekend": PALETTE["secondary"]},
    )
    fig.update_layout(showlegend=False)
    return apply_plotly_theme(fig, theme)


def plot_payment_distribution(payment_df: pd.DataFrame, theme: str = "light") -> go.Figure:
    fig = px.pie(
        payment_df,
        names="payment_type_label",
        values="trip_count",
        hole=0.48,
        title="Payment Method Distribution",
        color_discrete_sequence=PALETTE["categorical"],
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return apply_plotly_theme(fig, theme)


def plot_hour_weekday_heatmap(hm_df: pd.DataFrame, theme: str = "light") -> go.Figure:
    pivot = hm_df.pivot(index="pickup_weekday", columns="pickup_hour", values="trip_count").fillna(0)
    ordered_rows = [d for d in WEEKDAY_ORDER if d in pivot.index]
    pivot = pivot.reindex(ordered_rows)
    fig = px.imshow(
        pivot,
        aspect="auto",
        color_continuous_scale="Blues",
        title="Trip Demand Heatmap: Day of Week vs. Pickup Hour",
        labels={"x": "Pickup Hour", "y": "Day of Week", "color": "Trips"},
    )
    fig.update_xaxes(dtick=1)
    fig = apply_plotly_theme(fig, theme, height=400)
    fig.update_layout(hovermode="closest")
    return fig


def plot_histogram(
    df: pd.DataFrame,
    col: str,
    title: str,
    x_label: str,
    nbins: int = 40,
    clip_quantile: float | None = 0.99,
    theme: str = "light",
    color: str = PALETTE["primary"],
) -> go.Figure:
    series = pd.to_numeric(df[col], errors="coerce").dropna()
    subtitle = ""
    if clip_quantile is not None and not series.empty:
        cap = float(series.quantile(clip_quantile))
        plot_series = series[series <= cap]
        subtitle = f" (capped at {clip_quantile*100:.0f}th pct: {cap:.1f})"
    else:
        plot_series = series
    fig = px.histogram(
        x=plot_series,
        nbins=nbins,
        title=f"{title}{subtitle}",
        labels={"x": x_label, "y": "Trip Count"},
        color_discrete_sequence=[color],
    )
    return apply_plotly_theme(fig, theme)


def plot_fare_vs_distance(df: pd.DataFrame, sample_cap: int = 5000, theme: str = "light") -> go.Figure:
    cols = [c for c in ("trip_distance", "fare_amount", "payment_type_label", "trip_duration_min") if c in df.columns]
    valid = df[cols].dropna(subset=["trip_distance", "fare_amount"])
    if len(valid) > sample_cap:
        valid = valid.sample(n=sample_cap, random_state=42)
    color_col = "payment_type_label" if "payment_type_label" in valid.columns else None
    fig = px.scatter(
        valid,
        x="trip_distance",
        y="fare_amount",
        color=color_col,
        opacity=0.6,
        title=f"Metered Fare vs. Trip Distance (n={len(valid):,} sampled points)" if len(df) > sample_cap else "Metered Fare vs. Trip Distance",
        labels={"trip_distance": "Trip Distance (miles)", "fare_amount": "Metered Fare ($)", "payment_type_label": "Payment Method"},
        color_discrete_sequence=PALETTE["categorical"],
    )
    fig = apply_plotly_theme(fig, theme)
    fig.update_layout(hovermode="closest")
    return fig


def plot_ranked_bar(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    x_label: str,
    y_label: str,
    theme: str = "light",
    color: str = PALETTE["primary"],
) -> go.Figure:
    plot_df = df.sort_values(x_col, ascending=True)
    fig = px.bar(
        plot_df,
        x=x_col,
        y=y_col,
        orientation="h",
        title=title,
        labels={x_col: x_label, y_col: y_label},
        color_discrete_sequence=[color],
    )
    return apply_plotly_theme(fig, theme, height=max(360, 26 * len(plot_df) + 100))


# ---------------------------------------------------------------------------
# Static Matplotlib / Seaborn PNG figures for PDF Reporting
# ---------------------------------------------------------------------------

def render_report_charts_png(df: pd.DataFrame) -> dict[str, bytes]:
    """Generate clean high-DPI Matplotlib/Seaborn PNG chart buffers for the PDF report."""
    sns.set_theme(style="whitegrid")
    charts: dict[str, bytes] = {}

    # 1. Hourly demand bar chart
    if "pickup_hour" in df.columns and df["pickup_hour"].notna().any():
        fig, ax = plt.subplots(figsize=(7.5, 3.3), dpi=150)
        hr_counts = df["pickup_hour"].value_counts().sort_index()
        ax.bar(hr_counts.index.astype(int), hr_counts.values, color="#1D4ED8", alpha=0.9)
        ax.set_title("Hourly Trip Demand Distribution", fontsize=11, fontweight="bold", color="#0F172A")
        ax.set_xlabel("Pickup Hour (0-23)")
        ax.set_ylabel("Trip Count")
        ax.set_xticks(range(0, 24, 2))
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        charts["hourly_demand"] = buf.getvalue()

    # 2. Weekday fare revenue
    if "pickup_weekday" in df.columns and "fare_amount" in df.columns:
        fig, ax = plt.subplots(figsize=(7.5, 3.3), dpi=150)
        wd_rev = df.groupby("pickup_weekday")["fare_amount"].sum().reindex(WEEKDAY_ORDER).dropna()
        ax.bar(wd_rev.index, wd_rev.values, color="#0EA5E9", alpha=0.9)
        ax.set_title("Metered Fare Revenue by Weekday ($)", fontsize=11, fontweight="bold", color="#0F172A")
        ax.set_xlabel("Day of Week")
        ax.set_ylabel("Fare Revenue ($)")
        plt.xticks(rotation=20)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        charts["weekday_revenue"] = buf.getvalue()

    # 3. Fare vs Distance scatter (sampled)
    if "trip_distance" in df.columns and "fare_amount" in df.columns:
        valid = df[["trip_distance", "fare_amount"]].dropna()
        if len(valid) > 2500:
            valid = valid.sample(2500, random_state=42)
        if not valid.empty:
            fig, ax = plt.subplots(figsize=(7.5, 3.3), dpi=150)
            ax.scatter(valid["trip_distance"], valid["fare_amount"], alpha=0.35, s=14, color="#1D4ED8")
            ax.set_title("Metered Fare vs. Trip Distance", fontsize=11, fontweight="bold", color="#0F172A")
            ax.set_xlabel("Trip Distance (miles)")
            ax.set_ylabel("Metered Fare ($)")
            fig.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png")
            plt.close(fig)
            charts["fare_vs_distance"] = buf.getvalue()

    return charts
