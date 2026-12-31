"""Core analytical computations for KPIs, demand, revenue, trip behavior, and insights."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.feature_engineering import WEEKDAY_ORDER


def compute_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """
    Dynamically calculate executive KPIs from the active DataFrame.
    Returns explicit None/notes when a metric lacks valid underlying data.
    """
    total_trips = int(len(df))

    # Fare revenue (strictly fare_amount, distinct from total_amount)
    if "fare_amount" in df.columns and total_trips > 0:
        fare_series = pd.to_numeric(df["fare_amount"], errors="coerce").dropna()
        total_fare_revenue = float(fare_series.sum()) if not fare_series.empty else None
        avg_fare = float(fare_series.mean()) if not fare_series.empty else None
    else:
        total_fare_revenue = None
        avg_fare = None

    # Total collected amount (passenger payment including tips, tolls, taxes, surcharges)
    if "total_amount" in df.columns and total_trips > 0:
        total_amt_series = pd.to_numeric(df["total_amount"], errors="coerce").dropna()
        total_collected_amount = float(total_amt_series.sum()) if not total_amt_series.empty else None
    else:
        total_collected_amount = None

    # Distance
    if "trip_distance" in df.columns and total_trips > 0:
        dist_series = pd.to_numeric(df["trip_distance"], errors="coerce").dropna()
        avg_distance = float(dist_series.mean()) if not dist_series.empty else None
    else:
        avg_distance = None

    # Duration
    if "trip_duration_min" in df.columns and total_trips > 0:
        dur_series = pd.to_numeric(df["trip_duration_min"], errors="coerce").dropna()
        avg_duration = float(dur_series.mean()) if not dur_series.empty else None
    else:
        avg_duration = None

    # Total passengers — only valid if passenger_count exists, has positive values, and < 50% missing
    total_passengers: int | None = None
    passenger_note = "passenger_count column not present."
    if "passenger_count" in df.columns and total_trips > 0:
        pax = pd.to_numeric(df["passenger_count"], errors="coerce")
        non_null_ratio = pax.notna().mean()
        positive_pax = pax[pax > 0]
        if non_null_ratio >= 0.5 and len(positive_pax) > 0:
            total_passengers = int(positive_pax.sum())
            passenger_note = f"Computed from {int(pax.notna().sum()):,} trips with valid passenger records."
        else:
            passenger_note = "Insufficient valid positive passenger_count records for reliable summation."

    return {
        "total_trips": total_trips,
        "total_fare_revenue": total_fare_revenue,
        "total_collected_amount": total_collected_amount,
        "avg_fare": avg_fare,
        "avg_distance": avg_distance,
        "avg_duration": avg_duration,
        "total_passengers": total_passengers,
        "passenger_note": passenger_note,
    }


def compute_demand_aggregations(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute hourly, weekday, monthly, daily, weekend, and heatmap demand tables."""
    results: dict[str, pd.DataFrame] = {}

    if "pickup_date" in df.columns:
        daily = (
            df.dropna(subset=["pickup_date"])
            .groupby("pickup_date", as_index=False)
            .agg(
                trip_count=("pickup_date", "size"),
                fare_revenue=("fare_amount", "sum") if "fare_amount" in df.columns else ("pickup_date", "size"),
                total_collected=("total_amount", "sum") if "total_amount" in df.columns else ("pickup_date", "size"),
            )
            .sort_values("pickup_date")
        )
        results["daily"] = daily

    if "pickup_hour" in df.columns:
        hourly = (
            df.dropna(subset=["pickup_hour"])
            .groupby("pickup_hour", as_index=False)
            .agg(
                trip_count=("pickup_hour", "size"),
                avg_fare=("fare_amount", "mean") if "fare_amount" in df.columns else ("pickup_hour", "size"),
                fare_revenue=("fare_amount", "sum") if "fare_amount" in df.columns else ("pickup_hour", "size"),
            )
            .sort_values("pickup_hour")
        )
        results["hourly"] = hourly

    if "pickup_weekday" in df.columns:
        weekday = (
            df.dropna(subset=["pickup_weekday"])
            .groupby("pickup_weekday", as_index=False)
            .agg(
                trip_count=("pickup_weekday", "size"),
                avg_fare=("fare_amount", "mean") if "fare_amount" in df.columns else ("pickup_weekday", "size"),
                fare_revenue=("fare_amount", "sum") if "fare_amount" in df.columns else ("pickup_weekday", "size"),
            )
        )
        weekday["pickup_weekday"] = pd.Categorical(weekday["pickup_weekday"], categories=WEEKDAY_ORDER, ordered=True)
        results["weekday"] = weekday.sort_values("pickup_weekday").reset_index(drop=True)

    if "pickup_month" in df.columns:
        monthly = (
            df.dropna(subset=["pickup_month"])
            .groupby("pickup_month", as_index=False)
            .agg(
                trip_count=("pickup_month", "size"),
                fare_revenue=("fare_amount", "sum") if "fare_amount" in df.columns else ("pickup_month", "size"),
            )
            .sort_values("pickup_month")
        )
        results["monthly"] = monthly

    if "is_weekend" in df.columns:
        wknd = (
            df[df["is_weekend"].isin(["Weekday", "Weekend"])]
            .groupby("is_weekend", as_index=False)
            .agg(
                trip_count=("is_weekend", "size"),
                avg_fare=("fare_amount", "mean") if "fare_amount" in df.columns else ("is_weekend", "size"),
                fare_revenue=("fare_amount", "sum") if "fare_amount" in df.columns else ("is_weekend", "size"),
                avg_distance=("trip_distance", "mean") if "trip_distance" in df.columns else ("is_weekend", "size"),
            )
        )
        results["weekend_split"] = wknd

    if "pickup_weekday" in df.columns and "pickup_hour" in df.columns:
        hm = (
            df.dropna(subset=["pickup_weekday", "pickup_hour"])
            .groupby(["pickup_weekday", "pickup_hour"], as_index=False)
            .size()
            .rename(columns={"size": "trip_count"})
        )
        hm["pickup_weekday"] = pd.Categorical(hm["pickup_weekday"], categories=WEEKDAY_ORDER, ordered=True)
        results["hour_weekday_heatmap"] = hm.sort_values(["pickup_weekday", "pickup_hour"])

    return results


def compute_revenue_breakdown(df: pd.DataFrame) -> dict[str, Any]:
    """
    Compute revenue components, separating metered fare from tips, taxes, tolls, and surcharges.
    """
    component_cols = [
        ("fare_amount", "Metered Fare Revenue"),
        ("tip_amount", "Passenger Tips (Driver Gratuity)"),
        ("extra", "Peak / Night Extras"),
        ("mta_tax", "MTA Tax"),
        ("tolls_amount", "Tolls Reimbursement"),
        ("improvement_surcharge", "Improvement Surcharge"),
        ("congestion_surcharge", "Congestion Surcharge"),
        ("airport_fee", "Airport Fee"),
    ]
    rows: list[dict[str, Any]] = []
    for col, label in component_cols:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            rows.append(
                {
                    "Column": col,
                    "Component": label,
                    "Total ($)": round(float(vals.sum()), 2),
                    "Mean per Trip ($)": round(float(vals.mean()), 2) if not vals.empty else 0.0,
                    "Category": "Core Fare" if col == "fare_amount" else ("Tip" if col == "tip_amount" else "Tax / Toll / Surcharge"),
                }
            )

    breakdown_df = pd.DataFrame(rows)
    total_collected = (
        float(pd.to_numeric(df["total_amount"], errors="coerce").dropna().sum())
        if "total_amount" in df.columns
        else None
    )

    payment_df = pd.DataFrame()
    if "payment_type_label" in df.columns:
        agg_dict: dict[str, tuple[str, str]] = {"trip_count": ("payment_type_label", "size")}
        if "fare_amount" in df.columns:
            agg_dict["fare_revenue"] = ("fare_amount", "sum")
            agg_dict["avg_fare"] = ("fare_amount", "mean")
        if "tip_amount" in df.columns:
            agg_dict["total_tips"] = ("tip_amount", "sum")
            agg_dict["avg_tip"] = ("tip_amount", "mean")
        payment_df = df.groupby("payment_type_label", as_index=False).agg(**agg_dict).sort_values("trip_count", ascending=False)
        payment_df["share_pct"] = (payment_df["trip_count"] / len(df) * 100.0).round(2) if len(df) > 0 else 0.0

    return {
        "components": breakdown_df,
        "total_collected": total_collected,
        "payment_summary": payment_df,
    }


def detect_unusual_trips(
    df: pd.DataFrame,
    long_duration_min: float = 90.0,
    high_speed_mph: float = 65.0,
    high_fare_per_mile: float = 20.0,
) -> pd.DataFrame:
    """Identify unusual or anomalous trips using transparent domain thresholds."""
    if df.empty:
        return pd.DataFrame()

    flags = pd.Series("", index=df.index, dtype="object")

    def _tag(mask: pd.Series, msg: str) -> None:
        nonlocal flags
        if mask.any():
            flags = np.where(mask, np.where(flags == "", msg, flags + "; " + msg), flags)
            flags = pd.Series(flags, index=df.index, dtype="object")

    if "trip_duration_min" in df.columns:
        _tag(df["trip_duration_min"] > long_duration_min, f"Long duration (>{long_duration_min:.0f} min)")
    if "trip_speed_mph" in df.columns:
        _tag(df["trip_speed_mph"] > high_speed_mph, f"High speed (>{high_speed_mph:.0f} mph)")
    if "fare_per_mile" in df.columns:
        _tag(df["fare_per_mile"] > high_fare_per_mile, f"High fare/mile (>${high_fare_per_mile:.0f}/mi)")
    if "trip_distance" in df.columns and "fare_amount" in df.columns:
        _tag((df["trip_distance"] < 0.2) & (df["fare_amount"] > 25), "Short distance (<0.2 mi) with high fare (>$25)")

    unusual = df[flags != ""].copy()
    if not unusual.empty:
        unusual["unusual_reason"] = flags[flags != ""]
    return unusual


def generate_business_insights(df: pd.DataFrame) -> list[dict[str, str]]:
    """
    Generate structured, data-backed business insights with explicit non-causal recommendation labels.
    Each item has: topic, observation, metric, interpretation, recommendation.
    """
    insights: list[dict[str, str]] = []
    if df.empty:
        return insights

    # 1. Peak Hour Demand
    if "pickup_hour" in df.columns:
        hourly = df.groupby("pickup_hour").size()
        if not hourly.empty:
            peak_h = int(hourly.idxmax())
            peak_cnt = int(hourly.max())
            low_h = int(hourly.idxmin())
            low_cnt = int(hourly.min())
            share = peak_cnt / len(df) * 100.0
            insights.append(
                {
                    "topic": "Peak Travel Demand Hours",
                    "observation": f"Trip demand reaches its maximum at {peak_h:02d}:00–{peak_h:02d}:59 and is lowest at {low_h:02d}:00–{low_h:02d}:59.",
                    "metric": f"{peak_cnt:,} trips ({share:.1f}% of dataset) at {peak_h:02d}:00 vs {low_cnt:,} trips at {low_h:02d}:00.",
                    "interpretation": "Passenger demand exhibits clear diurnal concentration around commuting/evening activity windows.",
                    "recommendation": "Suggested Action (descriptive pattern, not causal proof): Align driver shift incentives and dispatch staging 30–45 minutes prior to the peak hour to reduce passenger wait times.",
                }
            )

    # 2. Top Pickup Location
    if "PU_Zone" in df.columns:
        zone_counts = df.groupby("PU_Zone").size().sort_values(ascending=False)
        if not zone_counts.empty:
            top_zone = str(zone_counts.index[0])
            top_cnt = int(zone_counts.iloc[0])
            top3_share = zone_counts.head(3).sum() / len(df) * 100.0
            insights.append(
                {
                    "topic": "Geographical Demand Concentration",
                    "observation": f"'{top_zone}' is the highest-volume pickup zone in the analyzed dataset.",
                    "metric": f"{top_cnt:,} pickups at {top_zone}; top 3 pickup zones account for {top3_share:.1f}% of all trips.",
                    "interpretation": "Ride-hailing demand is spatially concentrated in specific commercial, transit, or airport hubs.",
                    "recommendation": "Suggested Action (descriptive pattern, not causal proof): Prioritize standby fleet positioning near top pickup corridors while monitoring queue congestion.",
                }
            )

    # 3. Revenue Peak Window
    if "pickup_hour" in df.columns and "fare_amount" in df.columns:
        rev_hr = df.groupby("pickup_hour")["fare_amount"].sum()
        if not rev_hr.empty:
            top_rev_h = int(rev_hr.idxmax())
            top_rev_val = float(rev_hr.max())
            total_fare = float(df["fare_amount"].sum())
            rev_share = (top_rev_val / total_fare * 100.0) if total_fare > 0 else 0.0
            insights.append(
                {
                    "topic": "Hourly Fare Revenue Concentration",
                    "observation": f"Metered fare revenue peaks during hour {top_rev_h:02d}:00–{top_rev_h:02d}:59.",
                    "metric": f"${top_rev_val:,.2f} in fare revenue ({rev_share:.1f}% of total metered fare revenue).",
                    "interpretation": "Revenue peaks reflect the combined effect of trip volume and trip lengths/durations during that hour.",
                    "recommendation": "Suggested Action (descriptive pattern, not causal proof): Minimize planned vehicle maintenance and shift changeovers during peak revenue hours.",
                }
            )

    # 4. Distance-Fare Relationship
    if "trip_distance" in df.columns and "fare_amount" in df.columns:
        valid = df[["trip_distance", "fare_amount"]].dropna()
        if len(valid) >= 10 and valid["trip_distance"].std() > 0 and valid["fare_amount"].std() > 0:
            corr = float(valid["trip_distance"].corr(valid["fare_amount"]))
            med_fpm = float(df["fare_per_mile"].median()) if "fare_per_mile" in df.columns and df["fare_per_mile"].notna().any() else None
            fpm_text = f" Median metered fare per mile is ${med_fpm:.2f}/mi." if med_fpm is not None else ""
            insights.append(
                {
                    "topic": "Distance vs. Metered Fare Relationship",
                    "observation": f"Trip distance and metered fare show a {'strong' if corr > 0.7 else 'moderate' if corr > 0.4 else 'weak'} positive linear association.",
                    "metric": f"Pearson correlation r = {corr:.3f} across {len(valid):,} valid trips.{fpm_text}",
                    "interpretation": "While distance is the primary driver of metered fares, traffic delays (time charges) and flat-rate airport routes introduce dispersion.",
                    "recommendation": "Suggested Action (descriptive pattern, not causal proof): Monitor high fare-per-mile corridors separately to evaluate congestion impact on driver earnings per hour.",
                }
            )

    # 5. Payment Method & Tipping Behavior
    if "payment_type_label" in df.columns:
        pay_counts = df["payment_type_label"].value_counts()
        if not pay_counts.empty:
            top_pay = str(pay_counts.index[0])
            top_pay_pct = pay_counts.iloc[0] / len(df) * 100.0
            tip_detail = ""
            if "tip_amount" in df.columns:
                cc_tips = df.loc[df["payment_type_label"] == "Credit Card", "tip_amount"].mean()
                cash_tips = df.loc[df["payment_type_label"] == "Cash", "tip_amount"].mean()
                if pd.notna(cc_tips) and pd.notna(cash_tips):
                    tip_detail = f" Recorded average tip is ${cc_tips:.2f} for Credit Card vs ${cash_tips:.2f} for Cash (cash tips are typically unrecorded in TLC logs)."
            insights.append(
                {
                    "topic": "Payment Behavior & Tip Visibility",
                    "observation": f"'{top_pay}' is the dominant recorded payment method.",
                    "metric": f"{top_pay}: {int(pay_counts.iloc[0]):,} trips ({top_pay_pct:.1f}%).{tip_detail}",
                    "interpretation": "Digital card payments dominate urban taxi transactions and provide transparent gratuity tracking unlike cash payments.",
                    "recommendation": "Suggested Action (descriptive pattern, not causal proof): Maintain reliable contactless/card payment terminals in all fleet vehicles to prevent payment friction.",
                }
            )

    # 6. Unusual Trips & Operational Anomalies
    unusual = detect_unusual_trips(df)
    unusual_pct = (len(unusual) / len(df) * 100.0) if len(df) > 0 else 0.0
    if len(df) > 0:
        peak_anomaly_hour = "N/A"
        if not unusual.empty and "pickup_hour" in unusual.columns and unusual["pickup_hour"].notna().any():
            peak_anomaly_hour = f"{int(unusual['pickup_hour'].mode().iloc[0]):02d}:00"
        insights.append(
            {
                "topic": "Unusual Trips & Anomaly Concentration",
                "observation": f"{len(unusual):,} trips ({unusual_pct:.2f}% of analyzed records) exhibit unusual duration, speed, or fare-per-mile patterns.",
                "metric": f"Flagged unusual trips: {len(unusual):,}; most frequent pickup hour among flagged trips: {peak_anomaly_hour}.",
                "interpretation": "Anomalous trips may reflect severe traffic bottlenecks, airport flat fares, meter non-closure, or residual telemetry glitches.",
                "recommendation": "Suggested Action (descriptive pattern, not causal proof): Audit trips exceeding 90 minutes or $20/mile in the Trip Analysis page before pricing or SLA reporting.",
            }
        )

    return insights
