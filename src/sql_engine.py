"""SQLite and SQLAlchemy analytics engine with optional MySQL compatibility."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

DEFAULT_SQLITE_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "taxi_analytics.db"


@dataclass(frozen=True)
class BusinessQuery:
    """Metadata and SQL template for a predefined business query."""

    id: int
    title: str
    description: str
    required_columns: tuple[str, ...]
    sql: str


BUSINESS_QUERIES: list[BusinessQuery] = [
    BusinessQuery(
        id=1,
        title="Top 10 Pickup Locations",
        description="Identifies the 10 busiest pickup zones by trip count and share of pickups.",
        required_columns=("PULocationID", "PU_Zone"),
        sql="""
SELECT
    t.PULocationID AS location_id,
    COALESCE(z.Borough, t.PU_Borough, 'Unknown') AS borough,
    COALESCE(z.Zone, t.PU_Zone, 'Unknown') AS pickup_zone,
    COUNT(*) AS total_trips,
    ROUND(AVG(t.trip_distance), 2) AS avg_distance_miles,
    ROUND(AVG(t.fare_amount), 2) AS avg_fare_usd
FROM trips t
LEFT JOIN taxi_zones z
    ON t.PULocationID = z.LocationID
GROUP BY t.PULocationID, borough, pickup_zone
ORDER BY total_trips DESC
LIMIT 10;
""".strip(),
    ),
    BusinessQuery(
        id=2,
        title="Daily Trip Volume",
        description="Tracks daily trip counts, metered fare revenue, and average fare over time.",
        required_columns=("pickup_date", "fare_amount"),
        sql="""
SELECT
    pickup_date,
    COUNT(*) AS daily_trips,
    ROUND(SUM(fare_amount), 2) AS daily_fare_revenue,
    ROUND(AVG(fare_amount), 2) AS avg_fare_usd,
    ROUND(AVG(trip_distance), 2) AS avg_distance_miles
FROM trips
WHERE pickup_date IS NOT NULL
GROUP BY pickup_date
ORDER BY pickup_date ASC;
""".strip(),
    ),
    BusinessQuery(
        id=3,
        title="Revenue by Weekday",
        description="Compares metered fare revenue, trip volume, and average fare across days of the week.",
        required_columns=("pickup_weekday", "pickup_weekday_num", "fare_amount"),
        sql="""
SELECT
    pickup_weekday,
    COUNT(*) AS total_trips,
    ROUND(SUM(fare_amount), 2) AS total_fare_revenue,
    ROUND(AVG(fare_amount), 2) AS avg_fare_usd,
    ROUND(SUM(COALESCE(tip_amount, 0)), 2) AS total_recorded_tips
FROM trips
WHERE pickup_weekday IS NOT NULL
GROUP BY pickup_weekday, pickup_weekday_num
ORDER BY pickup_weekday_num ASC;
""".strip(),
    ),
    BusinessQuery(
        id=4,
        title="Average Fare by Hour",
        description="Analyzes hourly trip volume, average metered fare, and average fare per mile.",
        required_columns=("pickup_hour", "fare_amount"),
        sql="""
SELECT
    pickup_hour,
    COUNT(*) AS total_trips,
    ROUND(AVG(fare_amount), 2) AS avg_fare_usd,
    ROUND(SUM(fare_amount), 2) AS hourly_fare_revenue,
    ROUND(AVG(fare_per_mile), 2) AS avg_fare_per_mile
FROM trips
WHERE pickup_hour IS NOT NULL
GROUP BY pickup_hour
ORDER BY pickup_hour ASC;
""".strip(),
    ),
    BusinessQuery(
        id=5,
        title="Popular Pickup-Dropoff Routes",
        description="Ranks the most frequent origin-destination zone pairs and their average trip metrics.",
        required_columns=("PU_Zone", "DO_Zone", "fare_amount", "trip_distance"),
        sql="""
SELECT
    COALESCE(pu.Zone, t.PU_Zone, 'Unknown') AS pickup_zone,
    COALESCE(do.Zone, t.DO_Zone, 'Unknown') AS dropoff_zone,
    COUNT(*) AS trip_count,
    ROUND(AVG(t.trip_distance), 2) AS avg_distance_miles,
    ROUND(AVG(t.trip_duration_min), 1) AS avg_duration_min,
    ROUND(AVG(t.fare_amount), 2) AS avg_fare_usd
FROM trips t
LEFT JOIN taxi_zones pu ON t.PULocationID = pu.LocationID
LEFT JOIN taxi_zones do ON t.DOLocationID = do.LocationID
GROUP BY pickup_zone, dropoff_zone
ORDER BY trip_count DESC
LIMIT 15;
""".strip(),
    ),
    BusinessQuery(
        id=6,
        title="Highest Revenue-Generating Locations",
        description="Identifies pickup zones generating the largest cumulative metered fare revenue.",
        required_columns=("PULocationID", "PU_Zone", "fare_amount"),
        sql="""
SELECT
    t.PULocationID AS location_id,
    COALESCE(z.Borough, t.PU_Borough, 'Unknown') AS borough,
    COALESCE(z.Zone, t.PU_Zone, 'Unknown') AS pickup_zone,
    COUNT(*) AS total_trips,
    ROUND(SUM(t.fare_amount), 2) AS total_fare_revenue,
    ROUND(AVG(t.fare_amount), 2) AS avg_fare_usd
FROM trips t
LEFT JOIN taxi_zones z
    ON t.PULocationID = z.LocationID
GROUP BY t.PULocationID, borough, pickup_zone
ORDER BY total_fare_revenue DESC
LIMIT 15;
""".strip(),
    ),
    BusinessQuery(
        id=7,
        title="Weekday vs Weekend Performance",
        description="Contrasts operational volume, fare revenue, distance, and duration between weekdays and weekends.",
        required_columns=("is_weekend", "fare_amount", "trip_distance"),
        sql="""
SELECT
    is_weekend AS day_segment,
    COUNT(*) AS total_trips,
    ROUND(SUM(fare_amount), 2) AS total_fare_revenue,
    ROUND(AVG(fare_amount), 2) AS avg_fare_usd,
    ROUND(AVG(trip_distance), 2) AS avg_distance_miles,
    ROUND(AVG(trip_duration_min), 1) AS avg_duration_min
FROM trips
WHERE is_weekend IN ('Weekday', 'Weekend')
GROUP BY is_weekend
ORDER BY total_trips DESC;
""".strip(),
    ),
    BusinessQuery(
        id=8,
        title="Running Revenue Totals",
        description="Uses SQL window functions to compute cumulative daily fare revenue progression.",
        required_columns=("pickup_date", "fare_amount"),
        sql="""
WITH daily_summary AS (
    SELECT
        pickup_date,
        COUNT(*) AS daily_trips,
        ROUND(SUM(fare_amount), 2) AS daily_fare_revenue
    FROM trips
    WHERE pickup_date IS NOT NULL
    GROUP BY pickup_date
)
SELECT
    pickup_date,
    daily_trips,
    daily_fare_revenue,
    ROUND(SUM(daily_fare_revenue) OVER (ORDER BY pickup_date ASC), 2) AS running_fare_revenue,
    SUM(daily_trips) OVER (ORDER BY pickup_date ASC) AS running_trip_count
FROM daily_summary
ORDER BY pickup_date ASC;
""".strip(),
    ),
    BusinessQuery(
        id=9,
        title="Ranking Pickup Zones",
        description="Applies SQL RANK() / DENSE_RANK() window functions to rank pickup zones by revenue and volume.",
        required_columns=("PU_Zone", "fare_amount"),
        sql="""
WITH zone_metrics AS (
    SELECT
        COALESCE(z.Borough, t.PU_Borough, 'Unknown') AS borough,
        COALESCE(z.Zone, t.PU_Zone, 'Unknown') AS pickup_zone,
        COUNT(*) AS trip_count,
        ROUND(SUM(t.fare_amount), 2) AS total_fare_revenue,
        ROUND(AVG(t.fare_amount), 2) AS avg_fare_usd
    FROM trips t
    LEFT JOIN taxi_zones z ON t.PULocationID = z.LocationID
    GROUP BY borough, pickup_zone
)
SELECT
    RANK() OVER (ORDER BY total_fare_revenue DESC) AS revenue_rank,
    DENSE_RANK() OVER (ORDER BY trip_count DESC) AS volume_rank,
    borough,
    pickup_zone,
    trip_count,
    total_fare_revenue,
    avg_fare_usd
FROM zone_metrics
ORDER BY revenue_rank ASC
LIMIT 20;
""".strip(),
    ),
    BusinessQuery(
        id=10,
        title="Unusual Trip Identification",
        description="Detects trips with unusually long duration (>90 min), high speed (>65 mph), or high fare/mile (>$20/mi).",
        required_columns=("fare_amount", "trip_distance"),
        sql="""
SELECT
    tpep_pickup_datetime,
    COALESCE(PU_Zone, 'Unknown') AS pickup_zone,
    COALESCE(DO_Zone, 'Unknown') AS dropoff_zone,
    ROUND(trip_distance, 2) AS trip_distance_miles,
    ROUND(trip_duration_min, 1) AS trip_duration_min,
    ROUND(trip_speed_mph, 1) AS trip_speed_mph,
    ROUND(fare_amount, 2) AS fare_amount,
    ROUND(fare_per_mile, 2) AS fare_per_mile,
    CASE
        WHEN trip_duration_min > 90 THEN 'Long Duration (>90m)'
        WHEN trip_speed_mph > 65 THEN 'High Speed (>65 mph)'
        WHEN fare_per_mile > 20 THEN 'High Fare/Mile (>$20/mi)'
        WHEN trip_distance < 0.2 AND fare_amount > 25 THEN 'Short Distance / High Fare'
        ELSE 'Other Anomaly'
    END AS anomaly_flag
FROM trips
WHERE trip_duration_min > 90
   OR trip_speed_mph > 65
   OR fare_per_mile > 20
   OR (trip_distance < 0.2 AND fare_amount > 25)
ORDER BY fare_amount DESC
LIMIT 50;
""".strip(),
    ),
]


def get_sqlalchemy_engine(connection_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine for SQLite (default) or a user-supplied MySQL/DB URL."""
    if connection_url:
        return create_engine(connection_url, future=True)
    DEFAULT_SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}", future=True)


def sync_data_to_sql(
    df: pd.DataFrame,
    zone_lookup: pd.DataFrame | None = None,
    engine: Engine | None = None,
) -> Engine:
    """Load the active DataFrame and zone lookup table into the SQL engine."""
    eng = engine or get_sqlalchemy_engine()

    sql_df = df.copy()
    # Convert date/object columns cleanly for SQLite & MySQL compatibility
    if "pickup_date" in sql_df.columns:
        sql_df["pickup_date"] = sql_df["pickup_date"].astype(str).replace({"NaT": None, "None": None, "nan": None})
    if "pickup_month" in sql_df.columns:
        sql_df["pickup_month"] = sql_df["pickup_month"].astype(str).replace({"<NA>": None, "nan": None})

    # Ensure expected optional SQL columns exist as NULL if absent, so SQL queries stay resilient
    optional_sql_cols = [
        "PULocationID",
        "DOLocationID",
        "PU_Zone",
        "PU_Borough",
        "DO_Zone",
        "DO_Borough",
        "tip_amount",
        "trip_duration_min",
        "trip_speed_mph",
        "fare_per_mile",
    ]
    for col in optional_sql_cols:
        if col not in sql_df.columns:
            sql_df[col] = None

    sql_df.to_sql("trips", eng, if_exists="replace", index=False, chunksize=5000)

    if zone_lookup is not None and not zone_lookup.empty:
        zone_lookup.to_sql("taxi_zones", eng, if_exists="replace", index=False)
    else:
        empty_zones = pd.DataFrame(columns=["LocationID", "Borough", "Zone", "service_zone"])
        empty_zones.to_sql("taxi_zones", eng, if_exists="replace", index=False)

    return eng


def run_business_query(
    query: BusinessQuery,
    df_columns: list[str] | set[str],
    engine: Engine,
) -> tuple[pd.DataFrame, str | None]:
    """Execute one predefined BusinessQuery safely, checking required columns first."""
    col_set = set(df_columns)
    missing = [c for c in query.required_columns if c not in col_set]
    if missing:
        return pd.DataFrame(), f"Skipped: dataset is missing required column(s): {', '.join(missing)}"
    try:
        with engine.connect() as conn:
            result_df = pd.read_sql_query(text(query.sql), conn)
        return result_df, None
    except Exception as exc:
        return pd.DataFrame(), f"SQL execution error: {exc}"


def execute_custom_select(sql_text: str, engine: Engine) -> tuple[pd.DataFrame, str | None]:
    """Execute a read-only SELECT or WITH query against the active SQL engine."""
    cleaned = sql_text.strip().rstrip(";")
    if not cleaned:
        return pd.DataFrame(), "Please enter a SQL query."

    first_token = cleaned.split()[0].upper()
    if first_token not in {"SELECT", "WITH"}:
        return pd.DataFrame(), "Only read-only SELECT or WITH queries are permitted."

    forbidden = ("DROP ", "DELETE ", "UPDATE ", "INSERT ", "ALTER ", "TRUNCATE ", "ATTACH ", "PRAGMA ")
    upper_sql = f" {cleaned.upper()} "
    for kw in forbidden:
        if kw in upper_sql:
            return pd.DataFrame(), f"Query blocked: keyword '{kw.strip()}' is not allowed in read-only mode."

    try:
        with engine.connect() as conn:
            res = pd.read_sql_query(text(cleaned), conn)
        return res, None
    except Exception as exc:
        return pd.DataFrame(), f"SQL error: {exc}"
