"""End-to-end automated unit and integration tests for the analytics pipeline."""

from __future__ import annotations

import pandas as pd
import pytest

from src.analytics import (
    compute_demand_aggregations,
    compute_kpis,
    compute_revenue_breakdown,
    detect_unusual_trips,
    generate_business_insights,
)
from src.data_cleaner import CleaningConfig, clean_trip_data
from src.data_loader import (
    DEFAULT_SYNTHETIC_CSV_PATH,
    DEFAULT_SYNTHETIC_PARQUET_PATH,
    load_taxi_zone_lookup,
    load_trip_dataset,
)
from src.data_validator import validate_dataset
from src.feature_engineering import engineer_features
from src.report_generator import dataframe_to_csv_bytes, generate_pdf_report
from src.sql_engine import (
    BUSINESS_QUERIES,
    execute_custom_select,
    get_sqlalchemy_engine,
    run_business_query,
    sync_data_to_sql,
)
from src.visualizations import (
    plot_daily_revenue_trend,
    plot_daily_trips_trend,
    plot_fare_vs_distance,
    plot_hour_weekday_heatmap,
    plot_hourly_demand,
    plot_payment_distribution,
    render_report_charts_png,
)


def test_load_csv_and_parquet_synthetic() -> None:
    df_csv, meta_csv = load_trip_dataset(DEFAULT_SYNTHETIC_CSV_PATH)
    df_pq, meta_pq = load_trip_dataset(DEFAULT_SYNTHETIC_PARQUET_PATH)

    assert len(df_csv) == len(df_pq) > 3000
    assert meta_csv["file_format"] == "CSV"
    assert meta_pq["file_format"] == "PARQUET"
    assert meta_csv["missing_core_columns"] == []

    lookup = load_taxi_zone_lookup()
    assert not lookup.empty
    assert {"LocationID", "Borough", "Zone"}.issubset(lookup.columns)


def test_validation_and_transparent_cleaning() -> None:
    raw_df, _ = load_trip_dataset(DEFAULT_SYNTHETIC_PARQUET_PATH)
    raw_snapshot = raw_df.copy()

    val = validate_dataset(raw_df)
    assert val["duplicate_count"] >= 20
    assert val["completeness_pct"] < 100.0

    cleaned_df, audit_df, flagged_df = clean_trip_data(raw_df, CleaningConfig())
    # Raw DataFrame must remain untouched
    pd.testing.assert_frame_equal(raw_df, raw_snapshot)

    assert len(cleaned_df) < len(raw_df)
    assert not flagged_df.empty
    assert "anomaly_reasons" in flagged_df.columns
    expected_cols = {"Cleaning Step", "Original Records", "Records Flagged", "Records Removed", "Records Retained", "Action", "Reason"}
    assert expected_cols.issubset(audit_df.columns)
    assert int(audit_df["Records Retained"].iloc[-1]) == len(cleaned_df)


def test_feature_engineering_denominator_safety() -> None:
    sample = pd.DataFrame(
        {
            "tpep_pickup_datetime": ["2024-01-05 08:00:00", "2024-01-05 09:00:00"],
            "tpep_dropoff_datetime": ["2024-01-05 08:00:00", "2024-01-05 09:30:00"],
            "trip_distance": [0.0, 6.0],
            "fare_amount": [10.0, 24.0],
            "PULocationID": [161, 132],
            "DOLocationID": [230, 161],
            "payment_type": [1, 2],
        }
    )
    lookup = load_taxi_zone_lookup()
    enriched, stats = engineer_features(sample, lookup)

    assert stats["invalid_duration_denominators"] == 1
    assert stats["invalid_distance_denominators"] == 1
    assert pd.isna(enriched.loc[0, "trip_speed_mph"])
    assert pd.isna(enriched.loc[0, "fare_per_mile"])
    assert pytest.approx(enriched.loc[1, "trip_speed_mph"], 0.01) == 12.0
    assert pytest.approx(enriched.loc[1, "fare_per_mile"], 0.01) == 4.0
    assert enriched.loc[0, "PU_Zone"] == "Midtown Center"
    assert enriched.loc[1, "PU_Zone"] == "JFK Airport"


def test_analytics_sql_visualizations_and_pdf_report(tmp_path) -> None:
    raw_df, meta = load_trip_dataset(DEFAULT_SYNTHETIC_PARQUET_PATH)
    lookup = load_taxi_zone_lookup()
    cleaned_df, audit_df, _ = clean_trip_data(raw_df, CleaningConfig())
    enriched_df, _ = engineer_features(cleaned_df, lookup)

    kpis = compute_kpis(enriched_df)
    assert kpis["total_trips"] == len(enriched_df)
    assert kpis["total_fare_revenue"] > 0
    assert kpis["total_collected_amount"] > kpis["total_fare_revenue"]
    assert kpis["total_passengers"] > 0

    demand = compute_demand_aggregations(enriched_df)
    rev = compute_revenue_breakdown(enriched_df)
    unusual = detect_unusual_trips(enriched_df)
    insights = generate_business_insights(enriched_df)

    assert not demand["hourly"].empty
    assert not demand["weekday"].empty
    assert not rev["payment_summary"].empty
    assert not unusual.empty
    assert len(insights) >= 5

    # Visualizations smoke test
    assert plot_daily_trips_trend(demand["daily"]) is not None
    assert plot_daily_revenue_trend(demand["daily"]) is not None
    assert plot_hourly_demand(demand["hourly"]) is not None
    assert plot_payment_distribution(rev["payment_summary"]) is not None
    assert plot_hour_weekday_heatmap(demand["hour_weekday_heatmap"]) is not None
    assert plot_fare_vs_distance(enriched_df) is not None

    # SQL Engine (isolated temp SQLite file)
    db_file = tmp_path / "test_taxi.db"
    engine = get_sqlalchemy_engine(f"sqlite:///{db_file.as_posix()}")
    sync_data_to_sql(enriched_df, lookup, engine=engine)

    sql_results = {}
    for q in BUSINESS_QUERIES:
        q_df, err = run_business_query(q, enriched_df.columns, engine)
        assert err is None, f"Query {q.id} failed: {err}"
        assert not q_df.empty, f"Query {q.id} returned empty DataFrame"
        sql_results[f"Query {q.id}: {q.title}"] = q_df

    # Custom read-only SQL checks
    ok_df, ok_err = execute_custom_select("SELECT COUNT(*) AS cnt FROM trips", engine)
    assert ok_err is None
    assert int(ok_df.loc[0, "cnt"]) == len(enriched_df)

    _, blocked_err = execute_custom_select("DROP TABLE trips", engine)
    assert blocked_err is not None

    # PDF Report & CSV export
    val = validate_dataset(raw_df)
    pngs = render_report_charts_png(enriched_df)
    assert len(pngs) == 3

    pdf_bytes = generate_pdf_report(
        dataset_name=meta["source_name"],
        is_synthetic=True,
        kpis=kpis,
        validation_summary=val,
        audit_df=audit_df,
        eda_tables={"weekday": demand["weekday"], "payment_summary": rev["payment_summary"]},
        sql_results=sql_results,
        insights=insights,
        chart_pngs=pngs,
    )
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 10_000
    assert len(dataframe_to_csv_bytes(enriched_df)) > 1_000


def test_minimal_schema_graceful_handling() -> None:
    """Ensure datasets missing optional NYC columns (zones, payment, passengers) run without crashes."""
    minimal = pd.DataFrame(
        {
            "pickup_datetime": ["2024-02-01 08:15:00", "2024-02-01 17:45:00"],
            "dropoff_datetime": ["2024-02-01 08:30:00", "2024-02-01 18:10:00"],
            "distance": [2.5, 4.1],
            "fare": [12.0, 19.5],
        }
    )
    from src.data_loader import standardize_column_names

    norm_df, mapping = standardize_column_names(minimal)
    assert "tpep_pickup_datetime" in norm_df.columns
    assert "fare_amount" in norm_df.columns
    assert len(mapping) == 4

    cleaned, audit, _ = clean_trip_data(norm_df, CleaningConfig())
    enriched, _ = engineer_features(cleaned, zone_lookup=None)
    kpis = compute_kpis(enriched)
    assert kpis["total_trips"] == 2
    assert kpis["total_passengers"] is None
    assert kpis["total_fare_revenue"] == pytest.approx(31.5)


def test_streamlit_pages_render_without_errors() -> None:
    """Smoke-test app.py and all 10 pages using Streamlit AppTest with synthetic data loaded."""
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parent.parent
    raw_df, meta = load_trip_dataset(DEFAULT_SYNTHETIC_PARQUET_PATH)
    lookup = load_taxi_zone_lookup()
    cleaned_df, audit_df, flagged_df = clean_trip_data(raw_df, CleaningConfig())
    enriched_df, fe_stats = engineer_features(cleaned_df, lookup)
    val = validate_dataset(raw_df)

    # Test app.py landing and click Load Synthetic Sample (Parquet)
    at_home = AppTest.from_file(str(root / "app.py"), default_timeout=30)
    at_home.run()
    assert not at_home.exception

    page_files = sorted((root / "pages").glob("*.py"))
    assert len(page_files) == 10

    for page_path in page_files:
        at = AppTest.from_file(str(page_path), default_timeout=30)
        at.session_state["theme"] = "light"
        at.session_state["raw_df"] = raw_df
        at.session_state["dataset_meta"] = meta
        at.session_state["dataset_signature"] = meta["signature"]
        at.session_state["is_synthetic"] = True
        at.session_state["zone_lookup_df"] = lookup
        at.session_state["validation_summary"] = val
        at.session_state["cleaning_config"] = CleaningConfig()
        at.session_state["cleaned_df"] = cleaned_df
        at.session_state["audit_df"] = audit_df
        at.session_state["flagged_records_df"] = flagged_df
        at.session_state["enriched_df"] = enriched_df
        at.session_state["fe_stats"] = fe_stats
        at.session_state["data_mode"] = "Cleaned Dataset"
        at.session_state["cleaning_version"] = 1
        at.run()
        assert not at.exception, f"Page {page_path.name} raised exception: {at.exception}"

