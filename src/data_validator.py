"""Data validation engine for taxi trip datasets."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-column missing count, percentage, dtype, and non-null unique count."""
    total = len(df)
    rows: list[dict[str, Any]] = []
    for col in df.columns:
        missing = int(df[col].isna().sum())
        pct = (missing / total * 100.0) if total > 0 else 0.0
        rows.append(
            {
                "Column": col,
                "Data Type": str(df[col].dtype),
                "Missing Count": missing,
                "Missing (%)": round(pct, 2),
                "Non-Null Count": total - missing,
                "Unique Values": int(df[col].nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows)


def compute_duplicate_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Identify exact duplicate rows in the dataset."""
    if df.empty:
        return {"duplicate_count": 0, "duplicate_pct": 0.0, "sample_duplicates": pd.DataFrame()}
    dup_mask = df.duplicated(keep="first")
    dup_count = int(dup_mask.sum())
    dup_pct = round(dup_count / len(df) * 100.0, 2)
    sample = df[df.duplicated(keep=False)].head(50).copy()
    return {
        "duplicate_count": dup_count,
        "duplicate_pct": dup_pct,
        "sample_duplicates": sample,
    }


def validate_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """
    Run comprehensive structural, numerical, and datetime validation checks.

    Returns a dictionary with summary metrics, issue table, missing table, and duplicate info.
    """
    total_rows = len(df)
    missing_df = compute_missing_summary(df)
    dup_info = compute_duplicate_summary(df)

    checks: list[dict[str, Any]] = []

    def _add_check(category: str, check_name: str, count: int, severity: str, detail: str) -> None:
        pct = round((count / total_rows * 100.0), 2) if total_rows > 0 else 0.0
        checks.append(
            {
                "Category": category,
                "Check": check_name,
                "Flagged Rows": int(count),
                "Share (%)": pct,
                "Severity": severity if count > 0 else "Pass",
                "Detail": detail,
            }
        )

    # Duplicate check
    _add_check(
        "Integrity",
        "Exact Duplicate Rows",
        dup_info["duplicate_count"],
        "Warning",
        "Identical rows beyond the first occurrence.",
    )

    # Datetime checks
    has_pickup = "tpep_pickup_datetime" in df.columns
    has_dropoff = "tpep_dropoff_datetime" in df.columns

    if has_pickup:
        pu_dt = pd.to_datetime(df["tpep_pickup_datetime"], errors="coerce")
        _add_check(
            "Datetime",
            "Missing / Unparseable Pickup Timestamp",
            int(pu_dt.isna().sum()),
            "High",
            "Pickup timestamp is null or cannot be parsed as a valid datetime.",
        )
    else:
        pu_dt = None
        _add_check("Schema", "Missing Pickup Column", total_rows, "High", "tpep_pickup_datetime not found.")

    if has_dropoff:
        do_dt = pd.to_datetime(df["tpep_dropoff_datetime"], errors="coerce")
        _add_check(
            "Datetime",
            "Missing / Unparseable Dropoff Timestamp",
            int(do_dt.isna().sum()),
            "High",
            "Dropoff timestamp is null or cannot be parsed as a valid datetime.",
        )
    else:
        do_dt = None
        _add_check("Schema", "Missing Dropoff Column", total_rows, "High", "tpep_dropoff_datetime not found.")

    if pu_dt is not None and do_dt is not None:
        valid_both = pu_dt.notna() & do_dt.notna()
        duration_min = (do_dt - pu_dt).dt.total_seconds() / 60.0
        non_positive_dur = int((valid_both & (duration_min <= 0)).sum())
        long_dur = int((valid_both & (duration_min > 360)).sum())
        _add_check(
            "Datetime",
            "Dropoff <= Pickup Timestamp",
            non_positive_dur,
            "High",
            "Trip dropoff occurs at or before pickup timestamp.",
        )
        _add_check(
            "Outlier",
            "Extreme Duration (> 360 min)",
            long_dur,
            "Medium",
            "Trips exceeding 6 hours may indicate meter left running or timestamp errors.",
        )

    # Numerical checks
    if "fare_amount" in df.columns:
        fare = pd.to_numeric(df["fare_amount"], errors="coerce")
        _add_check(
            "Numerical",
            "Missing / Non-numeric Fare Amount",
            int(fare.isna().sum()),
            "High",
            "Fare amount is null or non-numeric.",
        )
        _add_check(
            "Numerical",
            "Negative Fare Amount (< 0)",
            int((fare < 0).sum()),
            "High",
            "Negative fares typically represent refunds, disputes, or voided adjustments.",
        )
        _add_check(
            "Numerical",
            "Zero Fare Amount (== 0)",
            int((fare == 0).sum()),
            "Medium",
            "Zero-dollar fares may represent promotional, voided, or erroneous records.",
        )

    if "trip_distance" in df.columns:
        dist = pd.to_numeric(df["trip_distance"], errors="coerce")
        _add_check(
            "Numerical",
            "Missing / Non-numeric Trip Distance",
            int(dist.isna().sum()),
            "High",
            "Trip distance is null or non-numeric.",
        )
        _add_check(
            "Numerical",
            "Zero or Negative Trip Distance (<= 0)",
            int((dist <= 0).sum()),
            "Medium",
            "Zero-distance trips can be immediate cancellations or GPS/meter failures.",
        )
        _add_check(
            "Outlier",
            "Extreme Trip Distance (> 100 miles)",
            int((dist > 100).sum()),
            "Medium",
            "Single taxi trips above 100 miles are rare and should be reviewed.",
        )

    if "passenger_count" in df.columns:
        pax = pd.to_numeric(df["passenger_count"], errors="coerce")
        _add_check(
            "Numerical",
            "Missing Passenger Count",
            int(pax.isna().sum()),
            "Low",
            "Driver or vendor did not record passenger count.",
        )
        _add_check(
            "Numerical",
            "Zero Passenger Count (== 0)",
            int((pax == 0).sum()),
            "Low",
            "Trips logged with 0 passengers; common default entry in some vendor logs.",
        )
        _add_check(
            "Outlier",
            "Invalid Passenger Count (< 0 or > 6)",
            int(((pax < 0) | (pax > 6)).sum()),
            "Medium",
            "Standard NYC yellow cabs accommodate 1–6 passengers.",
        )

    for amt_col, label in [("total_amount", "Total Amount"), ("tip_amount", "Tip Amount"), ("tolls_amount", "Tolls Amount")]:
        if amt_col in df.columns:
            vals = pd.to_numeric(df[amt_col], errors="coerce")
            _add_check(
                "Numerical",
                f"Negative {label} (< 0)",
                int((vals < 0).sum()),
                "Medium",
                f"Negative {label.lower()} entries indicate reversals or adjustments.",
            )

    checks_df = pd.DataFrame(checks)
    total_cells = total_rows * max(len(df.columns), 1)
    total_missing_cells = int(df.isna().sum().sum())
    completeness_pct = round((1.0 - total_missing_cells / total_cells) * 100.0, 2) if total_cells > 0 else 0.0

    high_issues = int((checks_df["Severity"] == "High").sum()) if not checks_df.empty else 0
    medium_issues = int((checks_df["Severity"] == "Medium").sum()) if not checks_df.empty else 0

    return {
        "total_rows": total_rows,
        "total_columns": len(df.columns),
        "completeness_pct": completeness_pct,
        "duplicate_count": dup_info["duplicate_count"],
        "duplicate_pct": dup_info["duplicate_pct"],
        "sample_duplicates": dup_info["sample_duplicates"],
        "missing_summary": missing_df,
        "checks_summary": checks_df,
        "high_issue_types": high_issues,
        "medium_issue_types": medium_issues,
        "numeric_columns": df.select_dtypes(include=[np.number]).columns.tolist(),
        "datetime_columns": df.select_dtypes(include=["datetime64[ns]", "datetime64[ns, UTC]", "datetimetz"]).columns.tolist(),
    }
