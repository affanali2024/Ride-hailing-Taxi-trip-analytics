"""Reproducible synthetic NYC-schema taxi dataset generator for testing and demos only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ZONE_WEIGHTS: list[tuple[int, float]] = [
    (161, 0.085),  # Midtown Center
    (237, 0.080),  # Upper East Side South
    (236, 0.075),  # Upper East Side North
    (162, 0.070),  # Midtown East
    (230, 0.065),  # Times Sq/Theatre District
    (186, 0.060),  # Penn Station/Madison Sq West
    (132, 0.055),  # JFK Airport
    (138, 0.055),  # LaGuardia Airport
    (170, 0.050),  # Murray Hill
    (142, 0.045),  # Lincoln Square East
    (234, 0.045),  # Union Sq
    (68, 0.045),   # East Chelsea
    (79, 0.040),   # East Village
    (239, 0.040),  # Upper West Side South
    (163, 0.035),  # Midtown North
    (164, 0.035),  # Midtown South
    (48, 0.030),   # Clinton East
    (249, 0.030),  # West Village
    (231, 0.025),  # TriBeCa/Civic Center
    (87, 0.020),   # Financial District North
    (211, 0.015),  # SoHo
]


def generate_synthetic_taxi_dataset(n_clean: int = 3000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic dataset following NYC Yellow Taxi Trip Record schema,
    including realistic diurnal demand and explicit data-quality anomalies for testing.

    NOTE: Synthetic data is strictly for application testing and demonstration.
    """
    rng = np.random.default_rng(seed)

    # Hourly weights (diurnal pattern)
    hour_probs = np.array([
        0.018, 0.012, 0.008, 0.006, 0.007, 0.012,
        0.026, 0.045, 0.062, 0.058, 0.052, 0.054,
        0.056, 0.055, 0.058, 0.060, 0.064, 0.074,
        0.078, 0.072, 0.058, 0.048, 0.040, 0.029,
    ])
    hour_probs = hour_probs / hour_probs.sum()

    base_date = pd.Timestamp("2024-01-01 00:00:00")
    days = rng.integers(0, 31, size=n_clean)
    hours = rng.choice(np.arange(24), size=n_clean, p=hour_probs)
    minutes = rng.integers(0, 60, size=n_clean)
    seconds = rng.integers(0, 60, size=n_clean)

    pickup_dt = base_date + pd.to_timedelta(days, unit="D") + pd.to_timedelta(hours, unit="h") + pd.to_timedelta(minutes, unit="m") + pd.to_timedelta(seconds, unit="s")

    zone_ids = np.array([z for z, _ in ZONE_WEIGHTS])
    zone_p = np.array([w for _, w in ZONE_WEIGHTS])
    zone_p = zone_p / zone_p.sum()

    pu_loc = rng.choice(zone_ids, size=n_clean, p=zone_p)
    do_loc = rng.choice(zone_ids, size=n_clean, p=zone_p)

    # Airport trips are longer
    is_airport = np.isin(pu_loc, [132, 138]) | np.isin(do_loc, [132, 138])
    distance = np.where(
        is_airport,
        rng.gamma(shape=4.5, scale=2.8, size=n_clean) + 3.5,
        rng.gamma(shape=1.8, scale=1.35, size=n_clean) + 0.35,
    )
    distance = np.round(np.clip(distance, 0.25, 38.0), 2)

    # Speed varies by hour (slower in daytime rush)
    rush_mask = np.isin(hours, [8, 9, 16, 17, 18, 19])
    avg_speed = np.where(
        is_airport,
        rng.normal(26.0, 5.0, size=n_clean),
        np.where(rush_mask, rng.normal(10.5, 2.5, size=n_clean), rng.normal(14.5, 3.2, size=n_clean)),
    )
    avg_speed = np.clip(avg_speed, 5.0, 48.0)
    duration_min = np.clip((distance / avg_speed) * 60.0 + rng.normal(1.2, 0.8, size=n_clean), 1.5, 110.0)
    dropoff_dt = pickup_dt + pd.to_timedelta(np.round(duration_min * 60).astype(int), unit="s")

    passenger_count = rng.choice([1, 2, 3, 4, 5, 6], size=n_clean, p=[0.71, 0.16, 0.05, 0.04, 0.025, 0.015]).astype(float)
    payment_type = rng.choice([1, 2, 3, 4], size=n_clean, p=[0.74, 0.23, 0.02, 0.01])

    # Metered fare calculation
    fare_amount = np.round(3.0 + distance * 3.05 + duration_min * 0.42 + rng.normal(0, 0.75, size=n_clean), 2)
    fare_amount = np.clip(fare_amount, 3.5, 190.0)

    extra = np.where(np.isin(hours, [16, 17, 18, 19]), 2.5, np.where(np.isin(hours, [20, 21, 22, 23, 0, 1, 2, 3, 4, 5]), 1.0, 0.0))
    mta_tax = np.full(n_clean, 0.50)
    improvement_surcharge = np.full(n_clean, 1.00)
    congestion_surcharge = np.where(np.isin(pu_loc, [132, 138]), 0.0, 2.50)
    airport_fee = np.where(np.isin(pu_loc, [132, 138]), 1.75, 0.0)
    tolls_amount = np.where(is_airport & (rng.random(n_clean) < 0.45), 6.94, 0.0)

    tip_pct = np.where(payment_type == 1, rng.choice([0.15, 0.18, 0.20, 0.22, 0.0], size=n_clean, p=[0.25, 0.30, 0.28, 0.10, 0.07]), 0.0)
    tip_amount = np.round(fare_amount * tip_pct, 2)
    total_amount = np.round(
        fare_amount + extra + mta_tax + tip_amount + tolls_amount + improvement_surcharge + congestion_surcharge + airport_fee,
        2,
    )

    df = pd.DataFrame(
        {
            "VendorID": rng.choice([1, 2], size=n_clean, p=[0.28, 0.72]),
            "tpep_pickup_datetime": pickup_dt,
            "tpep_dropoff_datetime": dropoff_dt,
            "passenger_count": passenger_count,
            "trip_distance": distance,
            "RatecodeID": np.where(pu_loc == 132, 2.0, 1.0),
            "store_and_fwd_flag": rng.choice(["N", "Y"], size=n_clean, p=[0.985, 0.015]),
            "PULocationID": pu_loc,
            "DOLocationID": do_loc,
            "payment_type": payment_type,
            "fare_amount": fare_amount,
            "extra": extra,
            "mta_tax": mta_tax,
            "tip_amount": tip_amount,
            "tolls_amount": tolls_amount,
            "improvement_surcharge": improvement_surcharge,
            "total_amount": total_amount,
            "congestion_surcharge": congestion_surcharge,
            "airport_fee": airport_fee,
        }
    )

    # Inject controlled, realistic anomalies to exercise validation & cleaning modules
    anomalies = df.sample(n=105, random_state=seed + 1).copy().reset_index(drop=True)
    # 1. Missing passenger_count (20 rows)
    anomalies.loc[0:19, "passenger_count"] = np.nan
    # 2. Zero passenger count (15 rows)
    anomalies.loc[20:34, "passenger_count"] = 0.0
    # 3. Invalid passenger count > 6 (5 rows)
    anomalies.loc[35:39, "passenger_count"] = 9.0
    # 4. Negative fares (15 rows)
    anomalies.loc[40:54, "fare_amount"] = -12.50
    anomalies.loc[40:54, "total_amount"] = -14.00
    # 5. Zero fares & zero distance (15 rows)
    anomalies.loc[55:69, "fare_amount"] = 0.0
    anomalies.loc[55:69, "trip_distance"] = 0.0
    # 6. Dropoff <= Pickup (10 rows)
    anomalies.loc[70:79, "tpep_dropoff_datetime"] = anomalies.loc[70:79, "tpep_pickup_datetime"] - pd.Timedelta(minutes=4)
    # 7. Missing dropoff timestamp (5 rows)
    anomalies.loc[80:84, "tpep_dropoff_datetime"] = pd.NaT
    # 8. Extreme speed / GPS jump (10 rows)
    anomalies.loc[85:94, "trip_distance"] = 72.0
    anomalies.loc[85:94, "tpep_dropoff_datetime"] = anomalies.loc[85:94, "tpep_pickup_datetime"] + pd.Timedelta(minutes=12)
    # 9. Legitimate-looking long-duration unusual trips (10 rows, retained after default cleaning if < 360 min)
    anomalies.loc[95:104, "trip_distance"] = 24.5
    anomalies.loc[95:104, "tpep_dropoff_datetime"] = anomalies.loc[95:104, "tpep_pickup_datetime"] + pd.Timedelta(minutes=115)
    anomalies.loc[95:104, "fare_amount"] = 112.00
    anomalies.loc[95:104, "total_amount"] = 128.50

    # Exact duplicates (25 rows)
    duplicates = df.sample(n=25, random_state=seed + 2).copy()

    combined = pd.concat([df, anomalies, duplicates], ignore_index=True)
    combined = combined.sample(frac=1.0, random_state=seed + 3).reset_index(drop=True)
    return combined


def save_synthetic_samples() -> tuple[Path, Path]:
    """Write synthetic CSV and Parquet test datasets to data/raw/."""
    raw_dir = Path(__file__).resolve().parent.parent / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_taxi_dataset()
    csv_path = raw_dir / "synthetic_nyc_taxi_sample.csv"
    parquet_path = raw_dir / "synthetic_nyc_taxi_sample.parquet"
    df.to_csv(csv_path, index=False)
    df.to_parquet(parquet_path, index=False)
    return csv_path, parquet_path


if __name__ == "__main__":
    c_path, p_path = save_synthetic_samples()
    print(f"Generated synthetic CSV: {c_path}")
    print(f"Generated synthetic Parquet: {p_path}")
