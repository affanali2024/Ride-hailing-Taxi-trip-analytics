"""Feature engineering module with denominator validation and zone enrichment."""

from __future__ import annotations

import numpy as np
import pandas as pd

PAYMENT_TYPE_MAP: dict[int, str] = {
    1: "Credit Card",
    2: "Cash",
    3: "No Charge",
    4: "Dispute",
    5: "Unknown",
    6: "Voided Trip",
}

WEEKDAY_ORDER: list[str] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def _classify_time_of_day(hour: float | int) -> str:
    if pd.isna(hour):
        return "Unknown"
    h = int(hour)
    if 0 <= h <= 5:
        return "Late Night (00-05)"
    if 6 <= h <= 9:
        return "Morning Rush (06-09)"
    if 10 <= h <= 15:
        return "Midday (10-15)"
    if 16 <= h <= 19:
        return "Evening Rush (16-19)"
    return "Night (20-23)"


def _map_payment_type(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() >= len(series) * 0.5 and numeric.notna().any():
        return numeric.map(lambda v: PAYMENT_TYPE_MAP.get(int(v), "Other / Unknown") if pd.notna(v) else "Missing")
    return series.fillna("Missing").astype(str).str.strip()


def engineer_features(
    df: pd.DataFrame,
    zone_lookup: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Compute validated derived temporal, operational, and geographical features.

    Returns:
        enriched_df: Copy of df with engineered feature columns.
        validation_stats: Counts of zero/invalid denominators handled safely.
    """
    out = df.copy()
    stats: dict[str, int] = {
        "invalid_duration_denominators": 0,
        "invalid_distance_denominators": 0,
        "unmatched_pickup_zones": 0,
        "unmatched_dropoff_zones": 0,
    }

    # Datetime features & trip duration
    if "tpep_pickup_datetime" in out.columns:
        out["tpep_pickup_datetime"] = pd.to_datetime(out["tpep_pickup_datetime"], errors="coerce")
        pu = out["tpep_pickup_datetime"]
        out["pickup_date"] = pu.dt.date
        out["pickup_hour"] = pu.dt.hour
        out["pickup_weekday_num"] = pu.dt.day_of_week
        out["pickup_weekday"] = pu.dt.day_name()
        out["pickup_month"] = pu.dt.to_period("M").astype(str)
        out.loc[pu.isna(), "pickup_month"] = pd.NA
        out["is_weekend"] = np.where(
            pu.dt.day_of_week >= 5,
            "Weekend",
            np.where(pu.notna(), "Weekday", "Unknown"),
        )
        out["time_of_day"] = out["pickup_hour"].map(_classify_time_of_day)

    if "tpep_pickup_datetime" in out.columns and "tpep_dropoff_datetime" in out.columns:
        out["tpep_dropoff_datetime"] = pd.to_datetime(out["tpep_dropoff_datetime"], errors="coerce")
        raw_dur = (out["tpep_dropoff_datetime"] - out["tpep_pickup_datetime"]).dt.total_seconds() / 60.0
        invalid_dur_mask = raw_dur.isna() | (raw_dur <= 0)
        stats["invalid_duration_denominators"] = int(invalid_dur_mask.sum())
        out["trip_duration_min"] = np.where(raw_dur > 0, raw_dur, np.nan)
    else:
        out["trip_duration_min"] = np.nan

    # Numeric coercions & denominator-safe metrics
    if "trip_distance" in out.columns:
        out["trip_distance"] = pd.to_numeric(out["trip_distance"], errors="coerce")
        invalid_dist_mask = out["trip_distance"].isna() | (out["trip_distance"] <= 0)
        stats["invalid_distance_denominators"] = int(invalid_dist_mask.sum())

    if "trip_distance" in out.columns and "trip_duration_min" in out.columns:
        valid_speed = (
            out["trip_distance"].notna()
            & (out["trip_distance"] >= 0)
            & out["trip_duration_min"].notna()
            & (out["trip_duration_min"] > 0)
        )
        out["trip_speed_mph"] = np.where(
            valid_speed,
            out["trip_distance"] / (out["trip_duration_min"] / 60.0),
            np.nan,
        )
    else:
        out["trip_speed_mph"] = np.nan

    if "fare_amount" in out.columns and "trip_distance" in out.columns:
        out["fare_amount"] = pd.to_numeric(out["fare_amount"], errors="coerce")
        valid_fpm = (
            out["fare_amount"].notna()
            & (out["fare_amount"] >= 0)
            & out["trip_distance"].notna()
            & (out["trip_distance"] > 0)
        )
        out["fare_per_mile"] = np.where(
            valid_fpm,
            out["fare_amount"] / out["trip_distance"],
            np.nan,
        )
    else:
        out["fare_per_mile"] = np.nan

    # Payment label
    if "payment_type" in out.columns:
        out["payment_type_label"] = _map_payment_type(out["payment_type"])

    # Transparent fee separation
    fee_cols = [c for c in ("extra", "mta_tax", "tolls_amount", "improvement_surcharge", "congestion_surcharge", "airport_fee") if c in out.columns]
    if fee_cols:
        fee_sum = pd.Series(0.0, index=out.index)
        for fc in fee_cols:
            fee_sum = fee_sum + pd.to_numeric(out[fc], errors="coerce").fillna(0.0)
        out["taxes_tolls_surcharges"] = fee_sum

    if "tip_amount" in out.columns and "fare_amount" in out.columns:
        tips = pd.to_numeric(out["tip_amount"], errors="coerce")
        fare = pd.to_numeric(out["fare_amount"], errors="coerce")
        valid_tip_pct = tips.notna() & fare.notna() & (fare > 0)
        out["tip_pct_of_fare"] = np.where(valid_tip_pct, (tips / fare) * 100.0, np.nan)

    # Geographical enrichment via Taxi Zone Lookup
    if zone_lookup is not None and not zone_lookup.empty:
        lookup = zone_lookup[["LocationID", "Borough", "Zone", "service_zone"]].drop_duplicates("LocationID")

        if "PULocationID" in out.columns:
            out["PULocationID"] = pd.to_numeric(out["PULocationID"], errors="coerce")
            pu_map = lookup.rename(
                columns={
                    "LocationID": "PULocationID",
                    "Borough": "PU_Borough",
                    "Zone": "PU_Zone",
                    "service_zone": "PU_service_zone",
                }
            )
            out = out.merge(pu_map, on="PULocationID", how="left")
            stats["unmatched_pickup_zones"] = int(out["PU_Zone"].isna().sum())
            out["PU_Borough"] = out["PU_Borough"].fillna("Unknown")
            out["PU_Zone"] = out["PU_Zone"].fillna(
                out["PULocationID"].apply(lambda x: f"Zone {int(x)}" if pd.notna(x) else "Unknown")
            )

        if "DOLocationID" in out.columns:
            out["DOLocationID"] = pd.to_numeric(out["DOLocationID"], errors="coerce")
            do_map = lookup.rename(
                columns={
                    "LocationID": "DOLocationID",
                    "Borough": "DO_Borough",
                    "Zone": "DO_Zone",
                    "service_zone": "DO_service_zone",
                }
            )
            out = out.merge(do_map, on="DOLocationID", how="left")
            stats["unmatched_dropoff_zones"] = int(out["DO_Zone"].isna().sum())
            out["DO_Borough"] = out["DO_Borough"].fillna("Unknown")
            out["DO_Zone"] = out["DO_Zone"].fillna(
                out["DOLocationID"].apply(lambda x: f"Zone {int(x)}" if pd.notna(x) else "Unknown")
            )

        if "PU_Zone" in out.columns and "DO_Zone" in out.columns:
            out["route_label"] = out["PU_Zone"].astype(str) + " -> " + out["DO_Zone"].astype(str)

    return out, stats
