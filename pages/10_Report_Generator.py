"""Page 10: PDF Analytical Report & CSV Table Generator."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.analytics import (
    compute_demand_aggregations,
    compute_kpis,
    compute_revenue_breakdown,
    detect_unusual_trips,
    generate_business_insights,
)
from src.report_generator import dataframe_to_csv_bytes, generate_pdf_report
from src.sql_engine import BUSINESS_QUERIES, run_business_query
from src.ui_components import (
    ensure_sql_synced,
    render_page_header,
    render_sidebar_controls,
    require_dataset_or_stop,
)
from src.visualizations import render_report_charts_png

st.set_page_config(page_title="Report Generator | Taxi Analytics", page_icon="📄", layout="wide")

render_sidebar_controls()
render_page_header(
    "10. Analytical Report & CSV Export Generator",
    "Compile an 11-section executive PDF report and export key analytical summary tables to CSV.",
)

df = require_dataset_or_stop()
meta = st.session_state.get("dataset_meta") or {"source_name": "Uploaded Dataset"}
val_summary = st.session_state.get("validation_summary") or {}
audit_df = st.session_state.get("audit_df")
is_synthetic = bool(st.session_state.get("is_synthetic", False))

kpis = compute_kpis(df)
demand = compute_demand_aggregations(df)
rev = compute_revenue_breakdown(df)
insights = generate_business_insights(df)

st.markdown("### Report Contents Checklist")
c1, c2 = st.columns(2)
with c1:
    st.markdown(
        """
        1. Project Introduction
        2. Dataset Summary & Executive KPIs
        3. Data Quality Report
        4. Cleaning Methodology & Audit Log
        5. Exploratory Data Analysis (EDA) Results
        6. Embedded Analytical Visualizations
        """
    )
with c2:
    st.markdown(
        """
        7. SQL Analysis Results
        8. Data-Backed Business Insights
        9. Suggested Operational Recommendations
        10. Analytical Limitations
        11. Conclusion
        """
    )

st.divider()

if st.button("Generate Executive PDF Report", type="primary"):
    with st.spinner("Rendering charts, executing SQL summaries, and compiling PDF..."):
        engine = ensure_sql_synced(df)
        sql_results: dict[str, pd.DataFrame] = {}
        for q in BUSINESS_QUERIES[:6]:
            q_df, err = run_business_query(q, df.columns, engine)
            if not err and not q_df.empty:
                sql_results[f"Query {q.id}: {q.title}"] = q_df

        eda_tables: dict[str, pd.DataFrame] = {}
        if "weekday" in demand and not demand["weekday"].empty:
            eda_tables["weekday"] = demand["weekday"]
        if not rev["payment_summary"].empty:
            eda_tables["payment_summary"] = rev["payment_summary"]

        chart_pngs = render_report_charts_png(df)
        pdf_bytes = generate_pdf_report(
            dataset_name=str(meta.get("source_name", "Dataset")),
            is_synthetic=is_synthetic,
            kpis=kpis,
            validation_summary=val_summary,
            audit_df=audit_df if audit_df is not None else pd.DataFrame(),
            eda_tables=eda_tables,
            sql_results=sql_results,
            insights=insights,
            chart_pngs=chart_pngs,
        )
        st.session_state["generated_pdf_bytes"] = pdf_bytes
    st.success("PDF analytical report generated successfully.")

if "generated_pdf_bytes" in st.session_state and st.session_state["generated_pdf_bytes"]:
    st.download_button(
        label="Download Analytical Report (PDF)",
        data=st.session_state["generated_pdf_bytes"],
        file_name="ride_hailing_taxi_analytics_report.pdf",
        mime="application/pdf",
        use_container_width=True,
    )

st.divider()
st.subheader("Export Analytical Tables (CSV)")

exp1, exp2, exp3, exp4 = st.columns(4)
with exp1:
    st.download_button(
        "Cleaned & Enriched Dataset",
        data=dataframe_to_csv_bytes(df),
        file_name="cleaned_enriched_trips.csv",
        mime="text/csv",
        use_container_width=True,
    )
with exp2:
    if audit_df is not None and not audit_df.empty:
        st.download_button(
            "Data Cleaning Audit Log",
            data=dataframe_to_csv_bytes(audit_df),
            file_name="data_cleaning_audit.csv",
            mime="text/csv",
            use_container_width=True,
        )
with exp3:
    if "hourly" in demand and not demand["hourly"].empty:
        st.download_button(
            "Hourly Demand Summary",
            data=dataframe_to_csv_bytes(demand["hourly"]),
            file_name="hourly_demand_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )
with exp4:
    unusual_df = detect_unusual_trips(df)
    if not unusual_df.empty:
        st.download_button(
            "Unusual Trips Table",
            data=dataframe_to_csv_bytes(unusual_df),
            file_name="unusual_trips.csv",
            mime="text/csv",
            use_container_width=True,
        )
