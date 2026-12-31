"""Page 1: Executive Overview Dashboard."""

from __future__ import annotations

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
    plot_daily_revenue_trend,
    plot_daily_trips_trend,
    plot_hourly_demand,
    plot_payment_distribution,
    plot_weekend_comparison,
)

st.set_page_config(page_title="Executive Overview | Taxi Analytics", page_icon="📊", layout="wide")

theme = render_sidebar_controls()
render_page_header(
    "01. Executive Overview",
    "High-level operational performance, trip volume, metered fare revenue, and demand patterns computed dynamically from the active dataset.",
)

df = require_dataset_or_stop()
df = apply_global_date_filter(df, key_prefix="exec")

if df.empty:
    st.warning("No records remain after applying the selected date filter.")
    st.stop()

kpis = compute_kpis(df)

# KPI Row
c1, c2, c3, c4, c5, c6 = st.columns(6)
with c1:
    render_kpi_card("Total Trips", f"{kpis['total_trips']:,}", st.session_state.get("data_mode", ""))
with c2:
    val_str = f"${kpis['total_fare_revenue']:,.2f}" if kpis["total_fare_revenue"] is not None else "N/A"
    sub_str = f"Collected: ${kpis['total_collected_amount']:,.2f}" if kpis["total_collected_amount"] is not None else "Metered fare_amount"
    render_kpi_card("Total Fare Revenue", val_str, sub_str)
with c3:
    avg_f = f"${kpis['avg_fare']:,.2f}" if kpis["avg_fare"] is not None else "N/A"
    render_kpi_card("Average Fare", avg_f, "Per trip (metered fare)")
with c4:
    avg_d = f"{kpis['avg_distance']:.2f} mi" if kpis["avg_distance"] is not None else "N/A"
    render_kpi_card("Avg Trip Distance", avg_d, "Miles per trip")
with c5:
    avg_dur = f"{kpis['avg_duration']:.1f} min" if kpis["avg_duration"] is not None else "N/A"
    render_kpi_card("Avg Trip Duration", avg_dur, "Pickup to dropoff")
with c6:
    pax_str = f"{kpis['total_passengers']:,}" if kpis["total_passengers"] is not None else "Unavailable"
    pax_sub = "Reported passenger total" if kpis["total_passengers"] is not None else "Missing/invalid column"
    render_kpi_card("Total Passengers", pax_str, pax_sub)

st.divider()

demand = compute_demand_aggregations(df)
rev = compute_revenue_breakdown(df)

# Row 1: Daily Trip & Revenue Trends
r1c1, r1c2 = st.columns(2)
with r1c1:
    if "daily" in demand and not demand["daily"].empty:
        st.plotly_chart(plot_daily_trips_trend(demand["daily"], theme=theme), use_container_width=True)
    else:
        st.info("Daily trend unavailable: pickup timestamp column missing.")
with r1c2:
    if "daily" in demand and not demand["daily"].empty and "fare_amount" in df.columns:
        st.plotly_chart(plot_daily_revenue_trend(demand["daily"], theme=theme), use_container_width=True)
    else:
        st.info("Revenue trend unavailable: fare_amount or pickup timestamp missing.")

# Row 2: Hourly Demand, Weekend Split, Payment Distribution
r2c1, r2c2, r2c3 = st.columns([1.25, 0.9, 1.0])
with r2c1:
    if "hourly" in demand and not demand["hourly"].empty:
        st.plotly_chart(plot_hourly_demand(demand["hourly"], theme=theme), use_container_width=True)
    else:
        st.info("Hourly demand unavailable.")
with r2c2:
    if "weekend_split" in demand and not demand["weekend_split"].empty:
        st.plotly_chart(plot_weekend_comparison(demand["weekend_split"], theme=theme), use_container_width=True)
    else:
        st.info("Weekday vs weekend breakdown unavailable.")
with r2c3:
    if not rev["payment_summary"].empty:
        st.plotly_chart(plot_payment_distribution(rev["payment_summary"], theme=theme), use_container_width=True)
    else:
        st.info("Payment distribution unavailable: payment_type missing.")
