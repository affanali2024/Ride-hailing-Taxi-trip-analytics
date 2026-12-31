"""Data loading, schema detection, and lookup-table management utilities."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any, BinaryIO

import pandas as pd

# Canonical column aliases (lowercase -> canonical NYC TLC column name)
COLUMN_ALIASES: dict[str, str] = {
    "vendorid": "VendorID",
    "vendor_id": "VendorID",
    "tpep_pickup_datetime": "tpep_pickup_datetime",
    "lpep_pickup_datetime": "tpep_pickup_datetime",
    "pickup_datetime": "tpep_pickup_datetime",
    "pickup_time": "tpep_pickup_datetime",
    "tpep_dropoff_datetime": "tpep_dropoff_datetime",
    "lpep_dropoff_datetime": "tpep_dropoff_datetime",
    "dropoff_datetime": "tpep_dropoff_datetime",
    "dropoff_time": "tpep_dropoff_datetime",
    "passenger_count": "passenger_count",
    "passengers": "passenger_count",
    "trip_distance": "trip_distance",
    "distance": "trip_distance",
    "ratecodeid": "RatecodeID",
    "rate_code_id": "RatecodeID",
    "store_and_fwd_flag": "store_and_fwd_flag",
    "pulocationid": "PULocationID",
    "pu_location_id": "PULocationID",
    "pickup_location_id": "PULocationID",
    "dolocationid": "DOLocationID",
    "do_location_id": "DOLocationID",
    "dropoff_location_id": "DOLocationID",
    "payment_type": "payment_type",
    "payment_method": "payment_type",
    "fare_amount": "fare_amount",
    "fare": "fare_amount",
    "extra": "extra",
    "mta_tax": "mta_tax",
    "tip_amount": "tip_amount",
    "tip": "tip_amount",
    "tolls_amount": "tolls_amount",
    "tolls": "tolls_amount",
    "improvement_surcharge": "improvement_surcharge",
    "total_amount": "total_amount",
    "congestion_surcharge": "congestion_surcharge",
    "airport_fee": "airport_fee",
    "pickup_latitude": "pickup_latitude",
    "pickup_longitude": "pickup_longitude",
    "dropoff_latitude": "dropoff_latitude",
    "dropoff_longitude": "dropoff_longitude",
}

CORE_EXPECTED_COLUMNS: list[str] = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "trip_distance",
    "fare_amount",
]

OPTIONAL_ANALYTICAL_COLUMNS: list[str] = [
    "VendorID",
    "passenger_count",
    "RatecodeID",
    "PULocationID",
    "DOLocationID",
    "payment_type",
    "extra",
    "mta_tax",
    "tip_amount",
    "tolls_amount",
    "improvement_surcharge",
    "total_amount",
    "congestion_surcharge",
    "airport_fee",
]

DEFAULT_LOOKUP_PATH = Path(__file__).resolve().parent.parent / "data" / "lookup" / "taxi_zone_lookup.csv"
DEFAULT_SYNTHETIC_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "synthetic_nyc_taxi_sample.csv"
DEFAULT_SYNTHETIC_PARQUET_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "synthetic_nyc_taxi_sample.parquet"


def standardize_column_names(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Map recognized column variants to canonical NYC TLC names without overwriting duplicates."""
    renamed: dict[str, str] = {}
    used_targets: set[str] = set(df.columns)
    for col in df.columns:
        key = str(col).strip().lower()
        target = COLUMN_ALIASES.get(key)
        if target and col != target and target not in used_targets:
            renamed[col] = target
            used_targets.add(target)
    if renamed:
        df = df.rename(columns=renamed)
    return df, renamed


def compute_dataset_signature(df: pd.DataFrame, source_name: str) -> str:
    """Compute a reproducible signature for an uploaded dataset to prevent cross-dataset leakage."""
    hasher = hashlib.sha256()
    hasher.update(source_name.encode("utf-8", errors="ignore"))
    hasher.update(f"|{df.shape[0]}x{df.shape[1]}|".encode("utf-8"))
    hasher.update("|".join(map(str, df.columns)).encode("utf-8"))
    if not df.empty:
        sample_csv = df.head(5).to_csv(index=False).encode("utf-8", errors="ignore")
        hasher.update(sample_csv)
    return hasher.hexdigest()[:16]


def load_trip_dataset(
    file_or_path: str | Path | BinaryIO,
    file_name: str | None = None,
    max_rows: int | None = None,
    random_sample: bool = False,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Load a CSV or Parquet taxi trip dataset safely.

    Args:
        file_or_path: File path or file-like uploaded buffer.
        file_name: Original filename (required when passing a file-like object).
        max_rows: Optional row cap to keep modest hardware responsive.
        random_sample: If True and rows exceed max_rows, sample randomly instead of head.
        random_state: Seed for reproducible sampling.

    Returns:
        Tuple of (loaded DataFrame, metadata dictionary).
    """
    if isinstance(file_or_path, (str, Path)):
        path = Path(file_or_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        resolved_name = file_name or path.name
        ext = path.suffix.lower()
        file_size_bytes = path.stat().st_size
        if ext == ".csv":
            df = _read_csv_with_fallback(path)
        elif ext in {".parquet", ".pq"}:
            df = pd.read_parquet(path)
        else:
            raise ValueError(f"Unsupported file extension '{ext}'. Upload a .csv or .parquet file.")
    else:
        resolved_name = file_name or getattr(file_or_path, "name", "uploaded_dataset")
        ext = Path(resolved_name).suffix.lower()
        raw_bytes = file_or_path.read()
        file_size_bytes = len(raw_bytes)
        if hasattr(file_or_path, "seek"):
            file_or_path.seek(0)
        buffer = io.BytesIO(raw_bytes)
        if ext == ".csv":
            df = _read_csv_with_fallback(buffer)
        elif ext in {".parquet", ".pq"}:
            df = pd.read_parquet(buffer)
        else:
            raise ValueError(f"Unsupported file extension '{ext}'. Upload a .csv or .parquet file.")

    original_total_rows = len(df)
    was_sampled = False
    if max_rows is not None and max_rows > 0 and len(df) > max_rows:
        was_sampled = True
        if random_sample:
            df = df.sample(n=max_rows, random_state=random_state).reset_index(drop=True)
        else:
            df = df.head(max_rows).copy()

    df, column_mapping = standardize_column_names(df)

    # Parse datetime columns softly if strings (preserve NaT for invalid strings for cleaning audit)
    for dt_col in ("tpep_pickup_datetime", "tpep_dropoff_datetime"):
        if dt_col in df.columns and not pd.api.types.is_datetime64_any_dtype(df[dt_col]):
            df[dt_col] = pd.to_datetime(df[dt_col], errors="coerce")

    metadata: dict[str, Any] = {
        "source_name": resolved_name,
        "file_format": ext.lstrip(".").upper() or "UNKNOWN",
        "file_size_mb": round(file_size_bytes / (1024 * 1024), 3),
        "original_row_count": original_total_rows,
        "loaded_row_count": len(df),
        "column_count": len(df.columns),
        "was_sampled": was_sampled,
        "column_mapping": column_mapping,
        "memory_mb": round(df.memory_usage(deep=True).sum() / (1024 * 1024), 3),
        "signature": compute_dataset_signature(df, resolved_name),
        "present_core_columns": [c for c in CORE_EXPECTED_COLUMNS if c in df.columns],
        "missing_core_columns": [c for c in CORE_EXPECTED_COLUMNS if c not in df.columns],
        "present_optional_columns": [c for c in OPTIONAL_ANALYTICAL_COLUMNS if c in df.columns],
    }
    return df, metadata


def _read_csv_with_fallback(source: Path | io.BytesIO) -> pd.DataFrame:
    """Read CSV trying UTF-8 first, falling back to latin-1 on decode errors."""
    try:
        return pd.read_csv(source, low_memory=False)
    except UnicodeDecodeError:
        if isinstance(source, io.BytesIO):
            source.seek(0)
        return pd.read_csv(source, encoding="latin-1", low_memory=False)


def load_taxi_zone_lookup(file_or_path: str | Path | BinaryIO | None = None) -> pd.DataFrame:
    """
    Load the NYC TLC taxi zone lookup table (LocationID, Borough, Zone, service_zone).
    Falls back to the bundled lookup file if file_or_path is None.
    """
    if file_or_path is None:
        if not DEFAULT_LOOKUP_PATH.exists():
            return pd.DataFrame(columns=["LocationID", "Borough", "Zone", "service_zone"])
        lookup_df = _read_csv_with_fallback(DEFAULT_LOOKUP_PATH)
    elif isinstance(file_or_path, (str, Path)):
        lookup_df = _read_csv_with_fallback(Path(file_or_path))
    else:
        raw_bytes = file_or_path.read()
        if hasattr(file_or_path, "seek"):
            file_or_path.seek(0)
        lookup_df = _read_csv_with_fallback(io.BytesIO(raw_bytes))

    # Normalize expected lookup column casing
    col_map: dict[str, str] = {}
    for col in lookup_df.columns:
        low = str(col).strip().lower()
        if low == "locationid":
            col_map[col] = "LocationID"
        elif low == "borough":
            col_map[col] = "Borough"
        elif low == "zone":
            col_map[col] = "Zone"
        elif low == "service_zone":
            col_map[col] = "service_zone"
    if col_map:
        lookup_df = lookup_df.rename(columns=col_map)

    required = {"LocationID", "Borough", "Zone"}
    missing = required - set(lookup_df.columns)
    if missing:
        raise ValueError(f"Taxi Zone Lookup file is missing required columns: {sorted(missing)}")

    if "service_zone" not in lookup_df.columns:
        lookup_df["service_zone"] = "Unknown"

    lookup_df["LocationID"] = pd.to_numeric(lookup_df["LocationID"], errors="coerce")
    lookup_df = lookup_df.dropna(subset=["LocationID"]).copy()
    lookup_df["LocationID"] = lookup_df["LocationID"].astype(int)
    lookup_df["Borough"] = lookup_df["Borough"].fillna("Unknown").astype(str)
    lookup_df["Zone"] = lookup_df["Zone"].fillna("Unknown").astype(str)
    lookup_df["service_zone"] = lookup_df["service_zone"].fillna("Unknown").astype(str)
    return lookup_df.drop_duplicates(subset=["LocationID"]).reset_index(drop=True)
