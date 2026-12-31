"""Main Streamlit entry point and Data Ingestion Hub for Ride-Hailing and Taxi Trip Analysis."""

from __future__ import annotations

import streamlit as st

from src.data_loader import (
    DEFAULT_SYNTHETIC_CSV_PATH,
    DEFAULT_SYNTHETIC_PARQUET_PATH,
    load_taxi_zone_lookup,
    load_trip_dataset,
)
from src.ui_components import (
    activate_dataset,
    refresh_zone_lookup,
    render_kpi_card,
    render_page_header,
    render_sidebar_controls,
)

st.set_page_config(
    page_title="Ride-Hailing & Taxi Trip Analysis",
    page_icon="🚕",
    layout="wide",
    initial_sidebar_state="expanded",
)

render_sidebar_controls()
render_page_header(
    "Ride-Hailing & Taxi Trip Analysis",
    "Enterprise transportation analytics platform — upload NYC Yellow Taxi trip records (CSV or Parquet) to validate, clean, analyze, query via SQL, and export executive reports.",
)

# ---------------------------------------------------------------------------
# Section 1: Data Source Ingestion & Lookup Configuration
# ---------------------------------------------------------------------------
col_upload, col_guide = st.columns([1.45, 1.0], gap="large")

with col_upload:
    st.subheader("1. Upload Trip Dataset (CSV or Parquet)")

    row_cap_choice = st.selectbox(
        "Laptop Memory Guard (Row Limit)",
        options=["Load all rows", "Sample 100,000 rows", "Sample 50,000 rows", "First 100,000 rows"],
        index=0,
        help="Official monthly NYC TLC Parquet files contain ~3M rows. Sampling keeps modest laptops fast and responsive.",
    )
    max_rows = None
    use_random_sample = False
    if row_cap_choice == "Sample 100,000 rows":
        max_rows, use_random_sample = 100_000, True
    elif row_cap_choice == "Sample 50,000 rows":
        max_rows, use_random_sample = 50_000, True
    elif row_cap_choice == "First 100,000 rows":
        max_rows, use_random_sample = 100_000, False

    uploaded_trip_file = st.file_uploader(
        "Select a taxi trip dataset (.csv or .parquet)",
        type=["csv", "parquet", "pq"],
        key="trip_file_uploader",
    )

    if uploaded_trip_file is not None:
        if st.button("Process Uploaded Dataset", type="primary", use_container_width=True):
            try:
                with st.spinner("Loading, normalizing schema, and validating dataset..."):
                    raw_df, meta = load_trip_dataset(
                        uploaded_trip_file,
                        file_name=uploaded_trip_file.name,
                        max_rows=max_rows,
                        random_sample=use_random_sample,
                    )
                    activate_dataset(raw_df, meta, is_synthetic=False)
                st.success(f"Loaded `{meta['source_name']}` ({meta['loaded_row_count']:,} rows x {meta['column_count']} columns).")
                st.rerun()
            except Exception as exc:
                st.error(f"Failed to load uploaded file: {exc}")

    st.markdown("##### Or Load Bundled Synthetic Test Dataset (For Evaluation & Testing)")
    btn_c1, btn_c2 = st.columns(2)
    with btn_c1:
        if st.button("Load Synthetic Sample (Parquet)", use_container_width=True):
            try:
                raw_df, meta = load_trip_dataset(DEFAULT_SYNTHETIC_PARQUET_PATH, max_rows=max_rows, random_sample=use_random_sample)
                activate_dataset(raw_df, meta, is_synthetic=True)
                st.success("Loaded synthetic Parquet test dataset.")
                st.rerun()
            except Exception as exc:
                st.error(f"Error loading synthetic Parquet: {exc}")
    with btn_c2:
        if st.button("Load Synthetic Sample (CSV)", use_container_width=True):
            try:
                raw_df, meta = load_trip_dataset(DEFAULT_SYNTHETIC_CSV_PATH, max_rows=max_rows, random_sample=use_random_sample)
                activate_dataset(raw_df, meta, is_synthetic=True)
                st.success("Loaded synthetic CSV test dataset.")
                st.rerun()
            except Exception as exc:
                st.error(f"Error loading synthetic CSV: {exc}")

with col_guide:
    st.subheader("2. Taxi Zone Lookup & Official Data Guide")
    uploaded_lookup = st.file_uploader(
        "Optional: Upload Official Taxi Zone Lookup (.csv)",
        type=["csv"],
        key="zone_lookup_uploader",
        help="Must include LocationID, Borough, and Zone columns. A core NYC TLC lookup file is bundled by default.",
    )
    if uploaded_lookup is not None:
        try:
            new_lookup = load_taxi_zone_lookup(uploaded_lookup)
            refresh_zone_lookup(new_lookup)
            st.success(f"Updated Taxi Zone Lookup ({len(new_lookup):,} zones).")
        except Exception as exc:
            st.error(f"Invalid lookup CSV: {exc}")

    lookup_df = st.session_state.get("zone_lookup_df")
    if lookup_df is not None:
        st.caption(f"Active Taxi Zone Lookup: **{len(lookup_df):,}** zones loaded.")

    with st.expander("How to Obtain Official NYC Yellow Taxi Data", expanded=True):
        st.markdown(
            """
            1. Visit the official NYC Taxi & Limousine Commission (TLC) portal:
               **https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page**
            2. Download any monthly **Yellow Taxi Trip Records (Parquet)** file (e.g., `yellow_tripdata_2024-01.parquet`).
            3. Optionally download the **Taxi Zone Lookup Table (CSV)** from the same page.
            4. Upload the file using the uploader on the left (use the *Sample 100,000 rows* option on modest laptops).
            """
        )

# ---------------------------------------------------------------------------
# Section 2: Active Dataset Diagnostics & Preview
# ---------------------------------------------------------------------------
raw_df = st.session_state.get("raw_df")
meta = st.session_state.get("dataset_meta")
val = st.session_state.get("validation_summary")

if raw_df is not None and meta is not None and val is not None:
    st.divider()
    st.subheader("3. Uploaded Dataset Summary & Initial Validation")

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Raw Rows", f"{meta['loaded_row_count']:,}", f"Source total: {meta['original_row_count']:,}")
    with k2:
        render_kpi_card("Columns", f"{meta['column_count']}", f"Format: {meta['file_format']} ({meta['file_size_mb']} MB)")
    with k3:
        render_kpi_card("Completeness", f"{val['completeness_pct']:.2f}%", f"Memory: {meta['memory_mb']} MB")
    with k4:
        render_kpi_card("Duplicate Rows", f"{val['duplicate_count']:,}", f"{val['duplicate_pct']:.2f}% of raw rows")
    with k5:
        clean_cnt = len(st.session_state.get("cleaned_df", raw_df))
        render_kpi_card("Post-Cleaning Rows", f"{clean_cnt:,}", "Adjust rules in Page 03")

    if meta.get("missing_core_columns"):
        st.warning(f"Missing core expected columns: {', '.join(meta['missing_core_columns'])}. Dependent charts will gracefully adapt.")
    if meta.get("column_mapping"):
        st.info(f"Normalized column aliases: {meta['column_mapping']}")

    tab_preview, tab_schema, tab_checks = st.tabs(["Raw Records Preview", "Columns & Missing Values", "Validation Checks"])

    with tab_preview:
        st.dataframe(raw_df.head(50), use_container_width=True)

    with tab_schema:
        st.dataframe(val["missing_summary"], use_container_width=True, hide_index=True)

    with tab_checks:
        st.dataframe(val["checks_summary"], use_container_width=True, hide_index=True)
else:
    st.divider()
    st.markdown(
        """
        ### Application Modules Available After Loading Data
        - **01 Executive Overview**: Dynamic KPIs, daily/hourly demand & revenue trends, payment split.
        - **02 Data Explorer**: Dimensions, data types, missingness, duplicates, statistics, filtering & CSV export.
        - **03 Data Cleaning**: Auditable rule configuration with flagged/removed/retained tracking.
        - **04 Demand Analysis**: Hourly, weekday, monthly, weekend vs weekday, and hour-weekday heatmap.
        - **05 Revenue Analysis**: Metered fare vs tips/taxes/tolls separation, fare vs distance, payment behavior.
        - **06 Trip Analysis**: Derived duration, speed, fare/mile, denominator validation, unusual trip detection.
        - **07 Geographical Analysis**: Zone-enriched pickup/dropoff rankings, top routes, borough breakdown.
        - **08 SQL Analysis**: 10 SQLite/SQLAlchemy business queries + custom read-only SQL editor.
        - **09 Business Insights**: Data-backed observations, metrics, interpretations & suggested actions.
        - **10 Report Generator**: Downloadable 11-section PDF analytical report & CSV tables.
        """
    )
