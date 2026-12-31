"""Page 8: SQL-Based Business Analysis using SQLite and SQLAlchemy (MySQL-compatible)."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.report_generator import dataframe_to_csv_bytes
from src.sql_engine import (
    BUSINESS_QUERIES,
    execute_custom_select,
    run_business_query,
)
from src.ui_components import (
    ensure_sql_synced,
    render_page_header,
    render_sidebar_controls,
    require_dataset_or_stop,
)
from src.visualizations import apply_plotly_theme

st.set_page_config(page_title="SQL Analysis | Taxi Analytics", page_icon="🗄️", layout="wide")

theme = render_sidebar_controls()
render_page_header(
    "08. SQL Business Analysis",
    "Execute 10 structured SQL analytical queries via SQLAlchemy against the synchronized SQLite database (with optional MySQL connection compatibility).",
)

df = require_dataset_or_stop()

# Optional database connection configuration
with st.expander("Database Connection Settings (SQLite Default / Optional MySQL)", expanded=False):
    st.markdown(
        "By default, data is synchronized into a local SQLite database (`data/processed/taxi_analytics.db`). "
        "To connect to MySQL instead, supply a SQLAlchemy URL such as `mysql+pymysql://user:password@host:3306/taxi_db`."
    )
    db_input = st.text_input(
        "Custom SQLAlchemy Connection URL (leave blank for SQLite)",
        value=st.session_state.get("custom_db_url", ""),
        placeholder="mysql+pymysql://user:password@localhost:3306/taxi_analytics",
    )
    if st.button("Apply Database Target"):
        st.session_state["custom_db_url"] = db_input.strip()
        st.session_state["sql_synced_key"] = None
        st.rerun()

try:
    with st.spinner("Synchronizing active dataset to SQL engine..."):
        engine = ensure_sql_synced(df)
    backend_name = engine.dialect.name.upper()
    st.success(f"SQL Engine Ready: **{backend_name}** (`trips`: {len(df):,} rows synced).")
except Exception as exc:
    st.error(f"Failed to connect/sync to custom database ({exc}). Falling back to local SQLite.")
    st.session_state["custom_db_url"] = ""
    st.session_state["sql_synced_key"] = None
    engine = ensure_sql_synced(df)

tab_predefined, tab_custom = st.tabs(["10 Predefined Business Queries", "Custom Read-Only SQL Explorer"])

with tab_predefined:
    query_titles = [f"{q.id}. {q.title}" for q in BUSINESS_QUERIES]
    selected_idx = st.selectbox(
        "Select Business Query to Inspect",
        options=list(range(len(BUSINESS_QUERIES))),
        format_func=lambda idx: query_titles[idx],
    )
    q = BUSINESS_QUERIES[selected_idx]

    st.markdown(f"### Query {q.id}: {q.title}")
    st.caption(q.description)

    c_sql, c_res = st.columns([1.0, 1.35], gap="large")
    with c_sql:
        st.markdown("**SQL Query**")
        st.code(q.sql, language="sql")
    with c_res:
        st.markdown("**Query Output**")
        res_df, err = run_business_query(q, df.columns, engine)
        if err:
            st.warning(err)
        elif res_df.empty:
            st.info("Query executed successfully and returned 0 rows.")
        else:
            st.dataframe(res_df, use_container_width=True, hide_index=True)
            st.download_button(
                label=f"Download Query {q.id} Results (CSV)",
                data=dataframe_to_csv_bytes(res_df),
                file_name=f"sql_query_{q.id:02d}.csv",
                mime="text/csv",
            )

            # Quick contextual chart if numeric + category columns exist
            num_cols = res_df.select_dtypes(include=["number"]).columns.tolist()
            cat_cols = [c for c in res_df.columns if c not in num_cols]
            if len(res_df) > 1 and num_cols:
                x_col = cat_cols[0] if cat_cols else res_df.columns[0]
                y_col = num_cols[-1] if len(num_cols) == 1 else (
                    "total_trips" if "total_trips" in num_cols else (
                        "running_fare_revenue" if "running_fare_revenue" in num_cols else num_cols[0]
                    )
                )
                if x_col != y_col:
                    fig = px.bar(res_df.head(15), x=x_col, y=y_col, title=f"{q.title} — Visual Summary", color_discrete_sequence=["#1D4ED8"])
                    st.plotly_chart(apply_plotly_theme(fig, theme, height=320), use_container_width=True)

    with st.expander("View & Run All 10 SQL Queries Summary"):
        for bq in BUSINESS_QUERIES:
            st.markdown(f"**{bq.id}. {bq.title}** — {bq.description}")
            r_df, r_err = run_business_query(bq, df.columns, engine)
            if r_err:
                st.warning(r_err)
            else:
                st.dataframe(r_df.head(10), use_container_width=True, hide_index=True)

with tab_custom:
    st.markdown("Run custom read-only `SELECT` or `WITH` SQL queries against tables `trips` and `taxi_zones`.")
    default_sql = "SELECT payment_type_label, COUNT(*) AS trips, ROUND(AVG(fare_amount), 2) AS avg_fare\nFROM trips\nGROUP BY payment_type_label\nORDER BY trips DESC;"
    custom_sql = st.text_area("SQL Query Editor", value=default_sql, height=150)
    if st.button("Run Custom Query", type="primary"):
        custom_res, custom_err = execute_custom_select(custom_sql, engine)
        if custom_err:
            st.error(custom_err)
        else:
            st.success(f"Returned {len(custom_res):,} row(s).")
            st.dataframe(custom_res, use_container_width=True, hide_index=True)
            if not custom_res.empty:
                st.download_button(
                    "Download Custom Query CSV",
                    data=dataframe_to_csv_bytes(custom_res),
                    file_name="custom_sql_results.csv",
                    mime="text/csv",
                )
