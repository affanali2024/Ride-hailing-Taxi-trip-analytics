"""Configurable, transparent data cleaning engine with full audit logging."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class CleaningConfig:
    """User-configurable data cleaning rules."""

    remove_duplicates: bool = True
    remove_missing_critical: bool = True
    remove_invalid_timestamps: bool = True
    remove_negative_fares: bool = True
    remove_zero_fares: bool = True
    remove_invalid_distance: bool = True
    max_distance_miles: float = 150.0
    remove_extreme_distance: bool = True
    validate_passenger_count: bool = True
    min_passengers: int = 1
    max_passengers: int = 6
    impute_missing_passenger_median: bool = False
    remove_duration_outliers: bool = True
    min_duration_min: float = 0.5
    max_duration_min: float = 360.0
    remove_speed_outliers: bool = True
    max_speed_mph: float = 85.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def flag_suspicious_records(df: pd.DataFrame, config: CleaningConfig) -> pd.DataFrame:
    """
    Create a non-destructive copy of df with boolean flag columns and a concatenated
    'anomaly_reasons' column explaining every quality issue found per row.
    """
    flagged = df.copy()
    reasons = pd.Series("", index=flagged.index, dtype="object")

    def _append_reason(mask: pd.Series, label: str) -> None:
        nonlocal reasons
        if mask.any():
            reasons = np.where(
                mask,
                np.where(reasons == "", label, reasons + "; " + label),
                reasons,
            )
            reasons = pd.Series(reasons, index=flagged.index, dtype="object")

    dup_mask = flagged.duplicated(keep="first")
    _append_reason(dup_mask, "Duplicate row")

    if "tpep_pickup_datetime" in flagged.columns and "tpep_dropoff_datetime" in flagged.columns:
        pu = pd.to_datetime(flagged["tpep_pickup_datetime"], errors="coerce")
        do = pd.to_datetime(flagged["tpep_dropoff_datetime"], errors="coerce")
        _append_reason(pu.isna() | do.isna(), "Missing/invalid timestamp")
        dur_min = (do - pu).dt.total_seconds() / 60.0
        _append_reason(pu.notna() & do.notna() & (dur_min <= 0), "Dropoff <= Pickup")
        _append_reason(
            pu.notna() & do.notna() & (dur_min > 0) & ((dur_min < config.min_duration_min) | (dur_min > config.max_duration_min)),
            f"Duration outside [{config.min_duration_min}, {config.max_duration_min}] min",
        )
    else:
        dur_min = pd.Series(np.nan, index=flagged.index)

    if "fare_amount" in flagged.columns:
        fare = pd.to_numeric(flagged["fare_amount"], errors="coerce")
        _append_reason(fare.isna(), "Missing fare")
        _append_reason(fare < 0, "Negative fare")
        _append_reason(fare == 0, "Zero fare")

    if "trip_distance" in flagged.columns:
        dist = pd.to_numeric(flagged["trip_distance"], errors="coerce")
        _append_reason(dist.isna(), "Missing distance")
        _append_reason(dist <= 0, "Zero/negative distance")
        _append_reason(dist > config.max_distance_miles, f"Distance > {config.max_distance_miles} mi")

        if dur_min.notna().any():
            valid_speed = dist.notna() & (dist > 0) & dur_min.notna() & (dur_min > 0)
            speed = pd.Series(np.nan, index=flagged.index)
            speed.loc[valid_speed] = dist.loc[valid_speed] / (dur_min.loc[valid_speed] / 60.0)
            _append_reason(valid_speed & (speed > config.max_speed_mph), f"Speed > {config.max_speed_mph} mph")

    if "passenger_count" in flagged.columns:
        pax = pd.to_numeric(flagged["passenger_count"], errors="coerce")
        _append_reason(pax.isna(), "Missing passenger count")
        _append_reason(
            pax.notna() & ((pax < config.min_passengers) | (pax > config.max_passengers)),
            f"Passenger count outside [{config.min_passengers}, {config.max_passengers}]",
        )

    flagged["anomaly_reasons"] = reasons
    flagged["is_flagged"] = flagged["anomaly_reasons"] != ""
    return flagged


def clean_trip_data(
    raw_df: pd.DataFrame,
    config: CleaningConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Apply configurable cleaning rules to a copy of raw_df while logging every step transparently.

    Returns:
        cleaned_df: Cleaned DataFrame (raw_df is never mutated).
        audit_df: Step-by-step audit summary (Original, Flagged, Removed, Retained, Action, Reason).
        flagged_records_df: Subset of raw_df rows that had one or more quality flags.
    """
    cfg = config or CleaningConfig()
    df = raw_df.copy()
    flagged_full = flag_suspicious_records(raw_df, cfg)
    flagged_records_df = flagged_full[flagged_full["is_flagged"]].copy()

    # Coerce numeric columns cleanly before rule evaluation
    numeric_cols = [
        "passenger_count",
        "trip_distance",
        "fare_amount",
        "extra",
        "mta_tax",
        "tip_amount",
        "tolls_amount",
        "improvement_surcharge",
        "total_amount",
        "congestion_surcharge",
        "airport_fee",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for dt_col in ("tpep_pickup_datetime", "tpep_dropoff_datetime"):
        if dt_col in df.columns and not pd.api.types.is_datetime64_any_dtype(df[dt_col]):
            df[dt_col] = pd.to_datetime(df[dt_col], errors="coerce")

    audit_rows: list[dict[str, Any]] = []

    def _apply_filter_step(
        step_name: str,
        bad_mask: pd.Series,
        enabled: bool,
        reason: str,
    ) -> None:
        nonlocal df
        orig_count = len(df)
        flagged_count = int(bad_mask.sum())
        if enabled and flagged_count > 0:
            df = df.loc[~bad_mask].copy()
            removed_count = flagged_count
            action = "Removed"
        elif enabled:
            removed_count = 0
            action = "Verified Clean (0 removed)"
        else:
            removed_count = 0
            action = "Flagged Only (Retained)"
        audit_rows.append(
            {
                "Cleaning Step": step_name,
                "Original Records": orig_count,
                "Records Flagged": flagged_count,
                "Records Removed": removed_count,
                "Records Retained": len(df),
                "Action": action,
                "Reason": reason,
            }
        )

    # 1. Exact duplicates
    dup_mask = df.duplicated(keep="first")
    _apply_filter_step(
        "Duplicate Records",
        dup_mask,
        cfg.remove_duplicates,
        "Exact duplicate rows inflate trip counts, passenger totals, and revenue metrics.",
    )

    # 2. Missing critical fields (timestamps, fare_amount, trip_distance)
    critical_cols = [c for c in ("tpep_pickup_datetime", "tpep_dropoff_datetime", "fare_amount", "trip_distance") if c in df.columns]
    if critical_cols:
        missing_crit_mask = df[critical_cols].isna().any(axis=1)
        _apply_filter_step(
            "Missing Critical Fields",
            missing_crit_mask,
            cfg.remove_missing_critical,
            f"Null or unparseable values in critical columns ({', '.join(critical_cols)}) prevent valid trip metrics.",
        )

    # 3. Invalid timestamps (dropoff <= pickup)
    if "tpep_pickup_datetime" in df.columns and "tpep_dropoff_datetime" in df.columns:
        valid_ts = df["tpep_pickup_datetime"].notna() & df["tpep_dropoff_datetime"].notna()
        invalid_ts_mask = valid_ts & (df["tpep_dropoff_datetime"] <= df["tpep_pickup_datetime"])
        _apply_filter_step(
            "Invalid Timestamps (Dropoff <= Pickup)",
            invalid_ts_mask,
            cfg.remove_invalid_timestamps,
            "Dropoff before or equal to pickup yields zero or negative trip duration.",
        )

    # 4. Negative fare amounts
    if "fare_amount" in df.columns:
        neg_fare_mask = df["fare_amount"].notna() & (df["fare_amount"] < 0)
        _apply_filter_step(
            "Negative Fare Amounts",
            neg_fare_mask,
            cfg.remove_negative_fares,
            "Negative fares represent refunds or adjustments rather than completed paid trips.",
        )

        # 5. Zero fare amounts
        zero_fare_mask = df["fare_amount"].notna() & (df["fare_amount"] == 0)
        _apply_filter_step(
            "Zero Fare Amounts",
            zero_fare_mask,
            cfg.remove_zero_fares,
            "Zero-dollar fares distort average fare per trip and fare-per-mile metrics.",
        )

    # 6. Invalid trip distance (<= 0)
    if "trip_distance" in df.columns:
        invalid_dist_mask = df["trip_distance"].notna() & (df["trip_distance"] <= 0)
        _apply_filter_step(
            "Non-Positive Trip Distance (<= 0 mi)",
            invalid_dist_mask,
            cfg.remove_invalid_distance,
            "Zero or negative distances cause division-by-zero in fare-per-mile and indicate non-trips.",
        )

        # 7. Extreme distance outliers
        extreme_dist_mask = df["trip_distance"].notna() & (df["trip_distance"] > cfg.max_distance_miles)
        _apply_filter_step(
            f"Extreme Distance (> {cfg.max_distance_miles} mi)",
            extreme_dist_mask,
            cfg.remove_extreme_distance,
            "Distances beyond regional urban bounds typically reflect GPS spikes or meter errors.",
        )

    # 8. Passenger count handling (optional median imputation for nulls, then range validation)
    if "passenger_count" in df.columns:
        missing_pax_mask = df["passenger_count"].isna()
        if cfg.impute_missing_passenger_median and missing_pax_mask.any():
            valid_pax = df.loc[~missing_pax_mask & (df["passenger_count"] >= cfg.min_passengers), "passenger_count"]
            median_pax = float(valid_pax.median()) if not valid_pax.empty else 1.0
            orig_count = len(df)
            flagged_pax_na = int(missing_pax_mask.sum())
            df.loc[missing_pax_mask, "passenger_count"] = median_pax
            audit_rows.append(
                {
                    "Cleaning Step": "Impute Missing Passenger Count",
                    "Original Records": orig_count,
                    "Records Flagged": flagged_pax_na,
                    "Records Removed": 0,
                    "Records Retained": len(df),
                    "Action": f"Imputed with median ({median_pax:.0f})",
                    "Reason": "Preserves trip records when vendor omitted passenger_count.",
                }
            )

        invalid_pax_mask = df["passenger_count"].notna() & (
            (df["passenger_count"] < cfg.min_passengers) | (df["passenger_count"] > cfg.max_passengers)
        )
        _apply_filter_step(
            f"Passenger Count Outside [{cfg.min_passengers}, {cfg.max_passengers}]",
            invalid_pax_mask,
            cfg.validate_passenger_count,
            "Zero or >6 passenger records violate standard taxi seating capacity and skew passenger totals.",
        )

    # 9. Duration & speed outliers
    if "tpep_pickup_datetime" in df.columns and "tpep_dropoff_datetime" in df.columns:
        valid_ts = df["tpep_pickup_datetime"].notna() & df["tpep_dropoff_datetime"].notna()
        dur_min = (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]).dt.total_seconds() / 60.0
        dur_outlier_mask = valid_ts & ((dur_min < cfg.min_duration_min) | (dur_min > cfg.max_duration_min))
        _apply_filter_step(
            f"Trip Duration Outside [{cfg.min_duration_min}, {cfg.max_duration_min}] min",
            dur_outlier_mask,
            cfg.remove_duration_outliers,
            "Sub-30s or >6h trips generally reflect accidental meter activation or unclosed shifts.",
        )

        if "trip_distance" in df.columns:
            dur_min_after = (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]).dt.total_seconds() / 60.0
            valid_speed = (
                df["tpep_pickup_datetime"].notna()
                & df["tpep_dropoff_datetime"].notna()
                & df["trip_distance"].notna()
                & (df["trip_distance"] > 0)
                & (dur_min_after > 0)
            )
            speed_mph = pd.Series(np.nan, index=df.index)
            speed_mph.loc[valid_speed] = df.loc[valid_speed, "trip_distance"] / (dur_min_after.loc[valid_speed] / 60.0)
            speed_outlier_mask = valid_speed & (speed_mph > cfg.max_speed_mph)
            _apply_filter_step(
                f"Average Speed > {cfg.max_speed_mph} mph",
                speed_outlier_mask,
                cfg.remove_speed_outliers,
                "Implausible urban speeds indicate timestamp corruption or GPS jumps.",
            )

    cleaned_df = df.reset_index(drop=True)
    audit_df = pd.DataFrame(audit_rows)
    return cleaned_df, audit_df, flagged_records_df
