"""Page 4: Taxi Trip Demand Analysis."""

from __future__ import annotations

import streamlit as st

from src.analytics import compute_demand_aggregations
from src.ui_components import (
    apply_global_date_filter,
    render_kpi_card,
    render_page_header,
    render_sidebar_controls,
    require_dataset_or_stop,
)
from src.visualizations import (
    plot_daily_trips_trend,
    plot_hour_weekday_heatmap,
    plot_hourly_demand,
    plot_monthly_demand,
    plot_weekday_metric,
    plot_weekend_comparison,
)

st.set_page_config(page_title="Demand Analysis | Taxi Analytics", page_icon="🕒", layout="wide")

theme = render_sidebar_controls()
render_page_header(
    "04. Demand Analysis",
    "Explore temporal trip demand across hours, weekdays, months, weekend vs. weekday patterns, and peak congestion windows.",
)

df = require_dataset_or_stop()
df = apply_global_date_filter(df, key_prefix="demand")
if df.empty:
    st.warning("No records match the selected date filter.")
    st.stop()

demand = compute_demand_aggregations(df)
hourly_df = demand.get("hourly")
weekday_df = demand.get("weekday")
monthly_df = demand.get("monthly")
wknd_df = demand.get("weekend_split")
daily_df = demand.get("daily")
hm_df = demand.get("hour_weekday_heatmap")

# Peak KPIs
peak_hr_str, peak_hr_sub = "N/A", ""
if hourly_df is not None and not hourly_df.empty:
    top_h_row = hourly_df.loc[hourly_df["trip_count"].idxmax()]
    low_h_row = hourly_df.loc[hourly_df["trip_count"].idxmin()]
    peak_hr_str = f"{int(top_h_row['pickup_hour']):02d}:00–{int(top_h_row['pickup_hour']):02d}:59"
    peak_hr_sub = f"{int(top_h_row['trip_count']):,} trips (Low: {int(low_h_row['pickup_hour']):02d}:00)"

peak_day_str, peak_day_sub = "N/A", ""
if weekday_df is not None and not weekday_df.empty:
    top_d_row = weekday_df.loc[weekday_df["trip_count"].idxmax()]
    peak_day_str = str(top_d_row["pickup_weekday"])
    peak_day_sub = f"{int(top_d_row['trip_count']):,} trips"

wknd_share_str, wknd_share_sub = "N/A", ""
if wknd_df is not None and not wknd_df.empty:
    tot_w = wknd_df["trip_count"].sum()
    wknd_cnt = wknd_df.loc[wknd_df["is_weekend"] == "Weekend", "trip_count"].sum()
    wkdy_cnt = wknd_df.loc[wknd_df["is_weekend"] == "Weekday", "trip_count"].sum()
    if tot_w > 0:
        wknd_share_str = f"{(wknd_cnt / tot_w * 100.0):.1f}% Weekend"
        wknd_share_sub = f"Weekday: {int(wkdy_cnt):,} | Weekend: {int(wknd_cnt):,}"

k1, k2, k3 = st.columns(3)
with k1:
    render_kpi_card("Peak Demand Hour", peak_hr_str, peak_hr_sub)
with k2:
    render_kpi_card("Busiest Day of Week", peak_day_str, peak_day_sub)
with k3:
    render_kpi_card("Weekend vs. Weekday Share", wknd_share_str, wknd_share_sub)

st.divider()

# Hourly & Weekday charts
c1, c2 = st.columns(2)
with c1:
    if hourly_df is not None and not hourly_df.empty:
        st.plotly_chart(plot_hourly_demand(hourly_df, theme=theme), use_container_width=True)
        top_3_hrs = hourly_df.sort_values("trip_count", ascending=False).head(3)["pickup_hour"].astype(int).tolist()
        st.caption(
            f"**Interpretation:** Demand concentrates around hours {', '.join(f'{h:02d}:00' for h in top_3_hrs)}, "
            "highlighting commuter and evening travel peaks when fleet dispatch capacity is most critical."
        )
with c2:
    if weekday_df is not None and not weekday_df.empty:
        st.plotly_chart(plot_weekday_metric(weekday_df, "trip_count", "Trips by Day of Week", "Number of Trips", theme=theme), use_container_width=True)
        low_d = weekday_df.loc[weekday_df["trip_count"].idxmin(), "pickup_weekday"]
        st.caption(
            f"**Interpretation:** {peak_day_str} records the highest trip volume while {low_d} records the lowest, "
            "reflecting weekday business/commuter cadence versus leisure days."
        )

# Heatmap & Time-of-Day Peak Periods
h1, h2 = st.columns([1.45, 1.0])
with h1:
    if hm_df is not None and not hm_df.empty:
        st.plotly_chart(plot_hour_weekday_heatmap(hm_df, theme=theme), use_container_width=True)
        st.caption(
            "**Interpretation:** The hour-by-weekday heatmap reveals how weekday morning/evening rush periods differ from "
            "weekend midday and late-night demand clusters."
        )
with h2:
    if "time_of_day" in df.columns:
        tod = df["time_of_day"].value_counts().reset_index()
        tod.columns = ["Time Window", "Trips"]
        tod["Share (%)"] = (tod["Trips"] / len(df) * 100.0).round(2)
        st.markdown("#### Peak Demand Periods")
        st.dataframe(tod, use_container_width=True, hide_index=True)
        if wknd_df is not None and not wknd_df.empty:
            st.plotly_chart(plot_weekend_comparison(wknd_df, theme=theme), use_container_width=True)

# Monthly & Daily Trends
m1, m2 = st.columns(2)
with m1:
    if monthly_df is not None and not monthly_df.empty:
        st.plotly_chart(plot_monthly_demand(monthly_df, theme=theme), use_container_width=True)
        st.caption(
            f"**Interpretation:** Monthly aggregation spans {len(monthly_df)} month(s) in the uploaded dataset, "
            "useful for spotting seasonal shifts when multi-month files are loaded."
        )
with m2:
    if daily_df is not None and not daily_df.empty:
        st.plotly_chart(plot_daily_trips_trend(daily_df, theme=theme), use_container_width=True)
        avg_daily = daily_df["trip_count"].mean()
        st.caption(
            f"**Interpretation:** Daily trip volume averages {avg_daily:,.1f} trips/day across {len(daily_df)} active date(s), "
            "exposing weekday-to-weekend oscillations or single-day anomalies."
        )
