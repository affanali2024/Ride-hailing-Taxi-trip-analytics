"""Page 2: Interactive Data Explorer."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data_validator import compute_duplicate_summary, compute_missing_summary
from src.report_generator import dataframe_to_csv_bytes
from src.ui_components import render_kpi_card, render_page_header, render_sidebar_controls, require_dataset_or_stop

st.set_page_config(page_title="Data Explorer | Taxi Analytics", page_icon="🔍", layout="wide")

render_sidebar_controls()
render_page_header(
    "02. Data Explorer",
    "Inspect dataset structure, data types, missing values, duplicates, descriptive statistics, unique values, and filter/export records.",
)

active_df = require_dataset_or_stop()
raw_df = st.session_state.get("raw_df", active_df)

dataset_choice = st.radio(
    "Explore Dataset Version",
    options=["Active Analysis Dataset (Feature-Enriched)", "Original Uploaded Raw Dataset"],
    horizontal=True,
)
df = active_df if dataset_choice.startswith("Active") else raw_df

missing_df = compute_missing_summary(df)
dup_info = compute_duplicate_summary(df)

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Rows", f"{len(df):,}")
with k2:
    render_kpi_card("Columns", f"{df.shape[1]}")
with k3:
    total_missing = int(df.isna().sum().sum())
    render_kpi_card("Total Missing Cells", f"{total_missing:,}")
with k4:
    render_kpi_card("Exact Duplicates", f"{dup_info['duplicate_count']:,}", f"{dup_info['duplicate_pct']:.2f}% of rows")

tab_preview, tab_types, tab_stats, tab_dups, tab_filter = st.tabs(
    ["Dataset Preview", "Types, Missing & Uniques", "Descriptive Statistics", "Duplicate Analysis", "Filter & Export"]
)

with tab_preview:
    n_rows = st.slider("Preview rows", min_value=10, max_value=min(500, max(len(df), 10)), value=min(50, max(len(df), 10)))
    st.dataframe(df.head(n_rows), use_container_width=True)

with tab_types:
    st.markdown("#### Column Inventory, Data Types, Missingness, and Unique Counts")
    st.dataframe(missing_df, use_container_width=True, hide_index=True)

    selected_col = st.selectbox("Inspect Top Unique Values for Column", options=list(df.columns))
    if selected_col:
        vc = df[selected_col].value_counts(dropna=False).head(25).reset_index()
        vc.columns = [selected_col, "Count"]
        vc["Share (%)"] = (vc["Count"] / len(df) * 100.0).round(2)
        st.dataframe(vc, use_container_width=True, hide_index=True)

with tab_stats:
    num_df = df.select_dtypes(include=["number"])
    if not num_df.empty:
        st.markdown("#### Numerical Descriptive Statistics")
        st.dataframe(num_df.describe().T.round(3), use_container_width=True)
    else:
        st.info("No numerical columns found.")

    cat_df = df.select_dtypes(exclude=["number", "datetime64[ns]", "datetimetz"])
    if not cat_df.empty:
        st.markdown("#### Categorical / Text Descriptive Summary")
        st.dataframe(cat_df.describe().T, use_container_width=True)

with tab_dups:
    st.write(f"Exact duplicate rows (beyond first occurrence): **{dup_info['duplicate_count']:,}** ({dup_info['duplicate_pct']:.2f}%)")
    if not dup_info["sample_duplicates"].empty:
        st.dataframe(dup_info["sample_duplicates"], use_container_width=True)
    else:
        st.success("No exact duplicate rows detected in this table.")

with tab_filter:
    st.markdown("#### Interactive Record Filter")
    filtered = df.copy()
    f1, f2, f3 = st.columns(3)

    with f1:
        if "fare_amount" in filtered.columns and pd.to_numeric(filtered["fare_amount"], errors="coerce").notna().any():
            fares = pd.to_numeric(filtered["fare_amount"], errors="coerce")
            min_f, max_f = float(fares.min()), float(fares.max())
            if min_f < max_f:
                sel_f = st.slider("Fare Amount Range ($)", min_value=min_f, max_value=max_f, value=(min_f, max_f))
                filtered = filtered[(fares >= sel_f[0]) & (fares <= sel_f[1])]

    with f2:
        if "trip_distance" in filtered.columns and pd.to_numeric(filtered["trip_distance"], errors="coerce").notna().any():
            dists = pd.to_numeric(filtered["trip_distance"], errors="coerce")
            min_d, max_d = float(dists.min()), float(dists.max())
            if min_d < max_d:
                sel_d = st.slider("Trip Distance Range (mi)", min_value=min_d, max_value=max_d, value=(min_d, max_d))
                filtered = filtered[(dists >= sel_d[0]) & (dists <= sel_d[1])]

    with f3:
        if "payment_type_label" in filtered.columns:
            pay_opts = sorted(filtered["payment_type_label"].dropna().unique().tolist())
            sel_pay = st.multiselect("Payment Method", options=pay_opts, default=pay_opts)
            if sel_pay:
                filtered = filtered[filtered["payment_type_label"].isin(sel_pay)]
        elif "PU_Borough" in filtered.columns:
            b_opts = sorted(filtered["PU_Borough"].dropna().unique().tolist())
            sel_b = st.multiselect("Pickup Borough", options=b_opts, default=b_opts)
            if sel_b:
                filtered = filtered[filtered["PU_Borough"].isin(sel_b)]

    st.caption(f"Filtered records: **{len(filtered):,}** of **{len(df):,}**")
    st.dataframe(filtered.head(200), use_container_width=True)

    st.download_button(
        label="Download Filtered Records (CSV)",
        data=dataframe_to_csv_bytes(filtered),
        file_name="filtered_taxi_records.csv",
        mime="text/csv",
    )
