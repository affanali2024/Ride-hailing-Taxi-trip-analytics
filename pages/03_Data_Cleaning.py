"""Page 3: Transparent Data Quality & Cleaning Engine."""

from __future__ import annotations

import streamlit as st

from src.data_cleaner import CleaningConfig
from src.report_generator import dataframe_to_csv_bytes
from src.ui_components import (
    render_kpi_card,
    render_page_header,
    render_sidebar_controls,
    run_cleaning_and_features,
)

st.set_page_config(page_title="Data Cleaning | Taxi Analytics", page_icon="🧹", layout="wide")

render_sidebar_controls()
render_page_header(
    "03. Data Cleaning & Quality Audit",
    "Configure cleaning rules transparently. Suspicious records are never silently deleted — every flagged, removed, and retained record is logged.",
)

raw_df = st.session_state.get("raw_df")
if raw_df is None or raw_df.empty:
    st.info("No active dataset loaded. Please upload or load a dataset on the Home page (`app.py`).")
    st.stop()

val = st.session_state.get("validation_summary")
cfg: CleaningConfig = st.session_state.get("cleaning_config", CleaningConfig())

# Quality Overview Cards
cleaned_df = st.session_state.get("cleaned_df", raw_df)
flagged_df = st.session_state.get("flagged_records_df")
orig_n = len(raw_df)
clean_n = len(cleaned_df)
removed_n = orig_n - clean_n
flagged_n = len(flagged_df) if flagged_df is not None else 0

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Original Raw Records", f"{orig_n:,}", "Preserved untouched")
with k2:
    render_kpi_card("Records Flagged", f"{flagged_n:,}", f"{(flagged_n / orig_n * 100.0):.2f}% of raw" if orig_n else "0%")
with k3:
    render_kpi_card("Records Removed", f"{removed_n:,}", f"{(removed_n / orig_n * 100.0):.2f}% removed" if orig_n else "0%")
with k4:
    render_kpi_card("Records Retained", f"{clean_n:,}", f"{(clean_n / orig_n * 100.0):.2f}% retained" if orig_n else "0%")

st.divider()

col_rules, col_audit = st.columns([1.0, 1.55], gap="large")

with col_rules:
    st.subheader("Configure Cleaning Rules")
    with st.form("cleaning_rules_form"):
        r_dup = st.checkbox("Remove exact duplicate rows", value=cfg.remove_duplicates)
        r_miss = st.checkbox("Remove rows missing critical timestamps/fare/distance", value=cfg.remove_missing_critical)
        r_ts = st.checkbox("Remove invalid timestamps (dropoff <= pickup)", value=cfg.remove_invalid_timestamps)
        r_neg_fare = st.checkbox("Remove negative fare amounts (< $0)", value=cfg.remove_negative_fares)
        r_zero_fare = st.checkbox("Remove zero fare amounts ($0)", value=cfg.remove_zero_fares)
        r_zero_dist = st.checkbox("Remove zero/negative trip distances (<= 0 mi)", value=cfg.remove_invalid_distance)
        r_ext_dist = st.checkbox("Remove extreme distance outliers", value=cfg.remove_extreme_distance)
        max_dist = st.number_input("Max valid trip distance (miles)", min_value=10.0, max_value=1000.0, value=float(cfg.max_distance_miles), step=10.0)

        st.markdown("**Passenger & Derived Metric Guards**")
        impute_pax = st.checkbox("Impute missing passenger_count with median", value=cfg.impute_missing_passenger_median)
        val_pax = st.checkbox("Remove invalid passenger counts", value=cfg.validate_passenger_count)
        pax_c1, pax_c2 = st.columns(2)
        with pax_c1:
            min_pax = st.number_input("Min passengers", min_value=0, max_value=6, value=int(cfg.min_passengers))
        with pax_c2:
            max_pax = st.number_input("Max passengers", min_value=1, max_value=12, value=int(cfg.max_passengers))

        r_dur = st.checkbox("Remove duration outliers", value=cfg.remove_duration_outliers)
        dur_c1, dur_c2 = st.columns(2)
        with dur_c1:
            min_dur = st.number_input("Min duration (min)", min_value=0.0, max_value=30.0, value=float(cfg.min_duration_min), step=0.5)
        with dur_c2:
            max_dur = st.number_input("Max duration (min)", min_value=30.0, max_value=1440.0, value=float(cfg.max_duration_min), step=30.0)

        r_spd = st.checkbox("Remove extreme average speed outliers", value=cfg.remove_speed_outliers)
        max_spd = st.number_input("Max average speed (mph)", min_value=30.0, max_value=200.0, value=float(cfg.max_speed_mph), step=5.0)

        submitted = st.form_submit_button("Apply Cleaning Rules", type="primary", use_container_width=True)
        if submitted:
            new_cfg = CleaningConfig(
                remove_duplicates=r_dup,
                remove_missing_critical=r_miss,
                remove_invalid_timestamps=r_ts,
                remove_negative_fares=r_neg_fare,
                remove_zero_fares=r_zero_fare,
                remove_invalid_distance=r_zero_dist,
                max_distance_miles=float(max_dist),
                remove_extreme_distance=r_ext_dist,
                validate_passenger_count=val_pax,
                min_passengers=int(min_pax),
                max_passengers=int(max_pax),
                impute_missing_passenger_median=impute_pax,
                remove_duration_outliers=r_dur,
                min_duration_min=float(min_dur),
                max_duration_min=float(max_dur),
                remove_speed_outliers=r_spd,
                max_speed_mph=float(max_spd),
            )
            run_cleaning_and_features(new_cfg)
            st.success("Cleaning rules applied and analytical views updated.")
            st.rerun()

with col_audit:
    st.subheader("Data Cleaning Audit Summary")
    audit_df = st.session_state.get("audit_df")
    if audit_df is not None and not audit_df.empty:
        st.dataframe(audit_df, use_container_width=True, hide_index=True)

    st.subheader("Raw Dataset Validation Diagnostics")
    if val is not None:
        st.dataframe(val["checks_summary"], use_container_width=True, hide_index=True)

    st.subheader("Inspect Flagged Suspicious Records")
    if flagged_df is not None and not flagged_df.empty:
        st.caption(f"Showing up to 200 of {len(flagged_df):,} flagged raw rows with explicit `anomaly_reasons` (raw dataset remains preserved).")
        st.dataframe(flagged_df.head(200), use_container_width=True)
    else:
        st.success("Zero suspicious records flagged under current thresholds.")

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="Download Cleaned Dataset (CSV)",
            data=dataframe_to_csv_bytes(cleaned_df),
            file_name="cleaned_taxi_dataset.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        if flagged_df is not None and not flagged_df.empty:
            st.download_button(
                label="Download Flagged Anomalies (CSV)",
                data=dataframe_to_csv_bytes(flagged_df),
                file_name="flagged_taxi_anomalies.csv",
                mime="text/csv",
                use_container_width=True,
            )
