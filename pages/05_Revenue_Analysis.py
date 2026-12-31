"""Page 5: Revenue and Fare Behavior Analysis."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.analytics import compute_demand_aggregations, compute_kpis, compute_revenue_breakdown
from src.ui_components import (
    apply_global_date_filter,
    render_kpi_card,
    render_page_header,
    render_sidebar_controls,
    require_dataset_or_stop,
)
from src.visualizations import (
    plot_fare_vs_distance,
    plot_histogram,
    plot_hourly_revenue,
    plot_payment_distribution,
    plot_weekday_metric,
)

st.set_page_config(page_title="Revenue Analysis | Taxi Analytics", page_icon="💵", layout="wide")

theme = render_sidebar_controls()
render_page_header(
    "05. Revenue Analysis",
    "Examine metered fare revenue, fare distributions, payment behavior, and tips — strictly separating core fares from taxes, tolls, surcharges, and total collected amounts.",
)

df = require_dataset_or_stop()
df = apply_global_date_filter(df, key_prefix="rev")
if df.empty:
    st.warning("No records match the selected date filter.")
    st.stop()

kpis = compute_kpis(df)
rev = compute_revenue_breakdown(df)
demand = compute_demand_aggregations(df)

st.info(
    "**Accounting Clarity:** `fare_amount` represents the metered base + distance/time fare. `total_amount` is the gross amount collected from passengers "
    "(including driver tips, government MTA/congestion taxes, airport fees, and bridge/tunnel tolls) and must not be equated directly with company net revenue."
)

# KPI Row
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        "Total Metered Fare",
        f"${kpis['total_fare_revenue']:,.2f}" if kpis["total_fare_revenue"] is not None else "N/A",
        "Sum of fare_amount",
    )
with k2:
    render_kpi_card(
        "Total Collected Amount",
        f"${kpis['total_collected_amount']:,.2f}" if kpis["total_collected_amount"] is not None else "N/A",
        "Includes tips, taxes, tolls & fees",
    )
with k3:
    render_kpi_card(
        "Average Fare per Trip",
        f"${kpis['avg_fare']:,.2f}" if kpis["avg_fare"] is not None else "N/A",
        "Mean metered fare_amount",
    )
with k4:
    avg_tip = float(pd.to_numeric(df["tip_amount"], errors="coerce").mean()) if "tip_amount" in df.columns else None
    render_kpi_card(
        "Avg Recorded Tip",
        f"${avg_tip:,.2f}" if avg_tip is not None else "N/A",
        "Cash tips typically unrecorded",
    )

# Component Breakdown Table
if not rev["components"].empty:
    st.subheader("Fare vs. Tips, Taxes, Tolls, and Surcharges Breakdown")
    st.dataframe(rev["components"], use_container_width=True, hide_index=True)

st.divider()

# Revenue by Hour & Weekday
c1, c2 = st.columns(2)
with c1:
    if "hourly" in demand and not demand["hourly"].empty and "fare_amount" in df.columns:
        st.plotly_chart(plot_hourly_revenue(demand["hourly"], theme=theme), use_container_width=True)
with c2:
    if "weekday" in demand and not demand["weekday"].empty and "fare_amount" in df.columns:
        st.plotly_chart(
            plot_weekday_metric(demand["weekday"], "fare_revenue", "Metered Fare Revenue by Weekday ($)", "Fare Revenue ($)", theme=theme),
            use_container_width=True,
        )

# Fare Distribution & Fare vs Distance
c3, c4 = st.columns(2)
with c3:
    if "fare_amount" in df.columns:
        st.plotly_chart(
            plot_histogram(df, "fare_amount", "Metered Fare Distribution", "Fare Amount ($)", theme=theme),
            use_container_width=True,
        )
with c4:
    if "fare_amount" in df.columns and "trip_distance" in df.columns:
        st.plotly_chart(plot_fare_vs_distance(df, theme=theme), use_container_width=True)

# Payment Method & Tip Analysis
st.divider()
st.subheader("Payment Method & Tip Analysis")
p1, p2 = st.columns([1.0, 1.3])
with p1:
    if not rev["payment_summary"].empty:
        st.plotly_chart(plot_payment_distribution(rev["payment_summary"], theme=theme), use_container_width=True)
    else:
        st.info("payment_type column not available.")
with p2:
    if not rev["payment_summary"].empty:
        st.markdown("#### Payment Method Metrics")
        st.dataframe(rev["payment_summary"].round(2), use_container_width=True, hide_index=True)
    if "tip_amount" in df.columns and "payment_type_label" in df.columns:
        cc_df = df[df["payment_type_label"] == "Credit Card"]
        if not cc_df.empty:
            cc_avg_tip = cc_df["tip_amount"].mean()
            cc_avg_pct = cc_df["tip_pct_of_fare"].mean() if "tip_pct_of_fare" in cc_df.columns else None
            pct_str = f" ({cc_avg_pct:.1f}% of metered fare)" if pd.notna(cc_avg_pct) else ""
            st.caption(f"**Tip Behavior:** Among Credit Card trips (where tips are logged electronically), average tip is **${cc_avg_tip:.2f}**{pct_str}.")
