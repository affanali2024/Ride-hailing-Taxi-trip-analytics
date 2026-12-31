"""Shared Streamlit session state, enterprise styling, sidebar controls, and KPI card components."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.data_cleaner import CleaningConfig, clean_trip_data
from src.data_loader import load_taxi_zone_lookup
from src.data_validator import validate_dataset
from src.feature_engineering import engineer_features
from src.sql_engine import get_sqlalchemy_engine, sync_data_to_sql


def init_session_state() -> None:
    """Initialize required session state keys safely."""
    defaults: dict[str, Any] = {
        "theme": "light",
        "raw_df": None,
        "dataset_meta": None,
        "dataset_signature": None,
        "is_synthetic": False,
        "zone_lookup_df": None,
        "validation_summary": None,
        "cleaning_config": CleaningConfig(),
        "cleaned_df": None,
        "audit_df": None,
        "flagged_records_df": None,
        "enriched_df": None,
        "raw_enriched_df": None,
        "fe_stats": None,
        "data_mode": "Cleaned Dataset",
        "cleaning_version": 0,
        "sql_synced_key": None,
        "custom_db_url": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    if st.session_state["zone_lookup_df"] is None:
        try:
            st.session_state["zone_lookup_df"] = load_taxi_zone_lookup()
        except Exception:
            st.session_state["zone_lookup_df"] = pd.DataFrame(columns=["LocationID", "Borough", "Zone", "service_zone"])


def activate_dataset(raw_df: pd.DataFrame, meta: dict[str, Any], is_synthetic: bool = False) -> None:
    """
    Load a new dataset into session state and reset all downstream artifacts
    to prevent data leakage between different uploaded files.
    """
    st.session_state["raw_df"] = raw_df.copy()
    st.session_state["dataset_meta"] = meta
    st.session_state["dataset_signature"] = meta.get("signature")
    st.session_state["is_synthetic"] = is_synthetic
    st.session_state["validation_summary"] = validate_dataset(raw_df)
    st.session_state["cleaning_config"] = CleaningConfig()
    st.session_state["sql_synced_key"] = None
    run_cleaning_and_features(CleaningConfig())


def run_cleaning_and_features(config: CleaningConfig) -> None:
    """Execute cleaning and feature engineering on the active raw dataset."""
    raw_df = st.session_state.get("raw_df")
    if raw_df is None:
        return
    lookup_df = st.session_state.get("zone_lookup_df")

    cleaned_df, audit_df, flagged_df = clean_trip_data(raw_df, config)
    enriched_df, fe_stats = engineer_features(cleaned_df, lookup_df)

    st.session_state["cleaning_config"] = config
    st.session_state["cleaned_df"] = cleaned_df
    st.session_state["audit_df"] = audit_df
    st.session_state["flagged_records_df"] = flagged_df
    st.session_state["enriched_df"] = enriched_df
    st.session_state["fe_stats"] = fe_stats
    st.session_state["raw_enriched_df"] = None
    st.session_state["cleaning_version"] = int(st.session_state.get("cleaning_version", 0)) + 1
    st.session_state["sql_synced_key"] = None


def refresh_zone_lookup(lookup_df: pd.DataFrame) -> None:
    """Update taxi zone lookup and re-run feature enrichment."""
    st.session_state["zone_lookup_df"] = lookup_df
    if st.session_state.get("raw_df") is not None:
        run_cleaning_and_features(st.session_state["cleaning_config"])


def get_active_df() -> pd.DataFrame | None:
    """Return the active engineered DataFrame (Cleaned by default, or Raw enriched if selected)."""
    if st.session_state.get("raw_df") is None:
        return None
    if st.session_state.get("data_mode") == "Raw Dataset (Uncleaned)":
        if st.session_state.get("raw_enriched_df") is None:
            raw_enr, _ = engineer_features(st.session_state["raw_df"], st.session_state.get("zone_lookup_df"))
            st.session_state["raw_enriched_df"] = raw_enr
        return st.session_state["raw_enriched_df"]
    return st.session_state.get("enriched_df")


def ensure_sql_synced(df: pd.DataFrame) -> Any:
    """Sync active DataFrame to SQLite/SQLAlchemy only when signature or cleaning version changes."""
    sig = st.session_state.get("dataset_signature")
    ver = st.session_state.get("cleaning_version", 0)
    mode = st.session_state.get("data_mode")
    db_url = st.session_state.get("custom_db_url", "").strip()
    sync_key = f"{sig}|{ver}|{mode}|{db_url}"

    engine = get_sqlalchemy_engine(db_url if db_url else None)
    if st.session_state.get("sql_synced_key") != sync_key:
        sync_data_to_sql(df, st.session_state.get("zone_lookup_df"), engine=engine)
        st.session_state["sql_synced_key"] = sync_key
    return engine


def inject_theme_css() -> str:
    """Inject enterprise light or dark CSS styling and return active theme name."""
    theme = st.session_state.get("theme", "light")
    if theme == "dark":
        css = """
        <style>
        .stApp { background-color: #0F172A; color: #E2E8F0; }
        section[data-testid="stSidebar"] { background-color: #111827; border-right: 1px solid #1E293B; }
        .kpi-card {
            background: #1E293B; border: 1px solid #334155; border-top: 3px solid #3B82F6;
            border-radius: 8px; padding: 14px 14px; margin-bottom: 10px; min-height: 110px;
        }
        .kpi-label { font-size: 0.74rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.04em; font-weight: 600; }
        .kpi-value { font-size: clamp(1.05rem, 1.35vw, 1.35rem); color: #F8FAFC; font-weight: 700; margin-top: 6px; white-space: nowrap; }
        .kpi-sub { font-size: 0.73rem; color: #94A3B8; margin-top: 4px; }
        .insight-card {
            background: #1E293B; border: 1px solid #334155; border-left: 4px solid #3B82F6;
            border-radius: 8px; padding: 16px 18px; margin-bottom: 14px;
        }
        .page-subtitle { color: #94A3B8; font-size: 0.95rem; margin-bottom: 1rem; }
        </style>
        """
    else:
        css = """
        <style>
        .stApp { background-color: #F8FAFC; color: #0F172A; }
        section[data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid #E2E8F0; }
        .kpi-card {
            background: #FFFFFF; border: 1px solid #E2E8F0; border-top: 3px solid #1D4ED8;
            border-radius: 8px; padding: 14px 14px; margin-bottom: 10px; min-height: 110px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .kpi-label { font-size: 0.74rem; color: #475569; text-transform: uppercase; letter-spacing: 0.04em; font-weight: 600; }
        .kpi-value { font-size: clamp(1.05rem, 1.35vw, 1.35rem); color: #0F172A; font-weight: 700; margin-top: 6px; white-space: nowrap; }
        .kpi-sub { font-size: 0.73rem; color: #64748B; margin-top: 4px; }
        .insight-card {
            background: #FFFFFF; border: 1px solid #E2E8F0; border-left: 4px solid #1D4ED8;
            border-radius: 8px; padding: 16px 18px; margin-bottom: 14px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .page-subtitle { color: #475569; font-size: 0.95rem; margin-bottom: 1rem; }
        </style>
        """
    st.markdown(css, unsafe_allow_html=True)
    return theme


def render_sidebar_controls() -> str:
    """Render shared sidebar navigation status, theme selector, and dataset mode."""
    init_session_state()
    with st.sidebar:
        st.markdown("### Analytics Controls")
        theme_choice = st.radio(
            "Interface Theme",
            options=["Light", "Dark"],
            index=0 if st.session_state["theme"] == "light" else 1,
            horizontal=True,
        )
        st.session_state["theme"] = theme_choice.lower()

        meta = st.session_state.get("dataset_meta")
        if meta is not None:
            st.divider()
            st.markdown("**Active Dataset**")
            st.caption(f"File: `{meta['source_name']}`")
            raw_rows = len(st.session_state["raw_df"]) if st.session_state.get("raw_df") is not None else 0
            clean_rows = len(st.session_state["cleaned_df"]) if st.session_state.get("cleaned_df") is not None else 0
            st.caption(f"Raw: **{raw_rows:,}** | Cleaned: **{clean_rows:,}**")
            if st.session_state.get("is_synthetic"):
                st.warning("Synthetic test dataset active (demo/testing only).")

            st.session_state["data_mode"] = st.radio(
                "Analysis View Mode",
                options=["Cleaned Dataset", "Raw Dataset (Uncleaned)"],
                index=0 if st.session_state.get("data_mode") == "Cleaned Dataset" else 1,
                help="Switch between the cleaned dataset and the original raw dataset.",
            )
        else:
            st.info("Upload a CSV/Parquet dataset on the Home page to begin.")

    return inject_theme_css()


def render_page_header(title: str, subtitle: str) -> None:
    """Render consistent page header and synthetic-data disclosure banner if applicable."""
    st.title(title)
    st.markdown(f"<div class='page-subtitle'>{subtitle}</div>", unsafe_allow_html=True)
    if st.session_state.get("is_synthetic"):
        st.warning(
            "**Synthetic Test Dataset Notice:** The currently loaded data is synthetically generated for testing and demonstration. "
            "All metrics are dynamically computed from this test file and do not represent official NYC TLC trip statistics."
        )


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    """Render a clean enterprise KPI card."""
    sub_html = f"<div class='kpi-sub'>{subtext}</div>" if subtext else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def require_dataset_or_stop() -> pd.DataFrame:
    """Ensure a dataset is loaded; otherwise guide the user cleanly back to Home."""
    df = get_active_df()
    if df is None or df.empty:
        st.info("No active dataset loaded. Please go to the **Home** page (`app.py`) to upload a CSV/Parquet file or load the synthetic test dataset.")
        st.stop()
    return df


def apply_global_date_filter(df: pd.DataFrame, key_prefix: str = "global") -> pd.DataFrame:
    """Provide an interactive global date range filter when pickup_date is available."""
    if "pickup_date" not in df.columns or df["pickup_date"].dropna().empty:
        return df

    valid_dates = pd.to_datetime(df["pickup_date"], errors="coerce").dropna()
    if valid_dates.empty:
        return df

    min_d = valid_dates.min().date()
    max_d = valid_dates.max().date()
    if min_d == max_d:
        st.caption(f"Date Filter: Single date present ({min_d})")
        return df

    col1, col2 = st.columns([2, 3])
    with col1:
        selected = st.date_input(
            "Filter by Pickup Date Range",
            value=(min_d, max_d),
            min_value=min_d,
            max_value=max_d,
            key=f"{key_prefix}_date_range",
        )
    if isinstance(selected, tuple) and len(selected) == 2:
        start_d, end_d = selected
        mask = (df["pickup_date"] >= start_d) & (df["pickup_date"] <= end_d)
        filtered = df.loc[mask].copy()
        with col2:
            st.caption(f"Showing **{len(filtered):,}** of **{len(df):,}** trips between `{start_d}` and `{end_d}`.")
        return filtered
    return df
