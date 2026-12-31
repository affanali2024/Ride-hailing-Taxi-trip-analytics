"""Page 6: Trip Characteristics, Derived Metrics, and Anomaly Analysis."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.analytics import detect_unusual_trips
from src.report_generator import dataframe_to_csv_bytes
from src.ui_components import (
    apply_global_date_filter,
    render_kpi_card,
    render_page_header,
    render_sidebar_controls,
    require_dataset_or_stop,
)
from src.visualizations import plot_fare_vs_distance, plot_histogram

st.set_page_config(page_title="Trip Analysis | Taxi Analytics", page_icon="🛣️", layout="wide")

theme = render_sidebar_controls()
render_page_header(
    "06. Trip Analysis & Derived Features",
    "Analyze trip distance, duration, average speed, fare per mile, denominator safety checks, and unusual trip outliers.",
)

df = require_dataset_or_stop()
df = apply_global_date_filter(df, key_prefix="trip")
if df.empty:
    st.warning("No records match the selected date filter.")
    st.stop()

avg_dist = float(df["trip_distance"].mean()) if "trip_distance" in df.columns and df["trip_distance"].notna().any() else None
avg_dur = float(df["trip_duration_min"].mean()) if "trip_duration_min" in df.columns and df["trip_duration_min"].notna().any() else None
avg_spd = float(df["trip_speed_mph"].mean()) if "trip_speed_mph" in df.columns and df["trip_speed_mph"].notna().any() else None
avg_fpm = float(df["fare_per_mile"].mean()) if "fare_per_mile" in df.columns and df["fare_per_mile"].notna().any() else None

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Avg Trip Distance", f"{avg_dist:.2f} mi" if avg_dist is not None else "N/A")
with k2:
    render_kpi_card("Avg Trip Duration", f"{avg_dur:.1f} min" if avg_dur is not None else "N/A")
with k3:
    render_kpi_card("Avg Trip Speed", f"{avg_spd:.1f} mph" if avg_spd is not None else "N/A")
with k4:
    render_kpi_card("Avg Fare per Mile", f"${avg_fpm:.2f}/mi" if avg_fpm is not None else "N/A")

# Derived feature denominator validation transparency
fe_stats = st.session_state.get("fe_stats") or {}
with st.expander("Derived Features & Denominator Validation Report", expanded=False):
    st.markdown(
        f"""
        - **Computed Derived Features:** `trip_duration_min`, `pickup_hour`, `pickup_weekday`, `pickup_month`, `trip_speed_mph`, `fare_per_mile`.
        - **Zero/Invalid Duration Denominators Handled Safely (`trip_duration_min <= 0` or null):** `{fe_stats.get('invalid_duration_denominators', 0):,}` rows set to `NaN` for `trip_speed_mph`.
        - **Zero/Invalid Distance Denominators Handled Safely (`trip_distance <= 0` or null):** `{fe_stats.get('invalid_distance_denominators', 0):,}` rows set to `NaN` for `fare_per_mile`.
        """
    )

# Distributions
c1, c2 = st.columns(2)
with c1:
    if "trip_distance" in df.columns and df["trip_distance"].notna().any():
        st.plotly_chart(
            plot_histogram(df, "trip_distance", "Trip Distance Distribution", "Trip Distance (miles)", theme=theme),
            use_container_width=True,
        )
with c2:
    if "trip_duration_min" in df.columns and df["trip_duration_min"].notna().any():
        st.plotly_chart(
            plot_histogram(df, "trip_duration_min", "Trip Duration Distribution", "Duration (minutes)", theme=theme, color="#0EA5E9"),
            use_container_width=True,
        )

c3, c4 = st.columns(2)
with c3:
    if "trip_speed_mph" in df.columns and df["trip_speed_mph"].notna().any():
        st.plotly_chart(
            plot_histogram(df, "trip_speed_mph", "Average Trip Speed Distribution", "Speed (mph)", theme=theme, color="#0F766E"),
            use_container_width=True,
        )
with c4:
    if "fare_amount" in df.columns and "trip_distance" in df.columns:
        st.plotly_chart(plot_fare_vs_distance(df, theme=theme), use_container_width=True)

# Long-Duration & Unusual Trip Identification
st.divider()
st.subheader("Long-Duration & Unusual Trip Investigation")
u1, u2, u3 = st.columns(3)
with u1:
    dur_thresh = st.slider("Long-duration threshold (min)", min_value=30, max_value=240, value=90, step=15)
with u2:
    spd_thresh = st.slider("High-speed threshold (mph)", min_value=35, max_value=120, value=65, step=5)
with u3:
    fpm_thresh = st.slider("High fare/mile threshold ($/mi)", min_value=5, max_value=50, value=20, step=5)

unusual_df = detect_unusual_trips(
    df,
    long_duration_min=float(dur_thresh),
    high_speed_mph=float(spd_thresh),
    high_fare_per_mile=float(fpm_thresh),
)

if unusual_df.empty:
    st.success("No trips triggered the selected unusual-trip thresholds.")
else:
    st.warning(f"Identified **{len(unusual_df):,}** unusual trips ({len(unusual_df) / len(df) * 100.0:.2f}% of active dataset).")
    display_cols = [
        c
        for c in (
            "tpep_pickup_datetime",
            "PU_Zone",
            "DO_Zone",
            "trip_distance",
            "trip_duration_min",
            "trip_speed_mph",
            "fare_amount",
            "fare_per_mile",
            "unusual_reason",
        )
        if c in unusual_df.columns
    ]
    st.dataframe(unusual_df[display_cols].head(200), use_container_width=True)
    st.download_button(
        "Download Unusual Trips (CSV)",
        data=dataframe_to_csv_bytes(unusual_df[display_cols]),
        file_name="unusual_taxi_trips.csv",
        mime="text/csv",
    )
