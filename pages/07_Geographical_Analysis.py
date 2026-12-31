"""Page 7: Geographical Analysis using Taxi Zone Lookup Data."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui_components import (
    apply_global_date_filter,
    render_kpi_card,
    render_page_header,
    render_sidebar_controls,
    require_dataset_or_stop,
)
from src.visualizations import apply_plotly_theme, plot_ranked_bar

st.set_page_config(page_title="Geographical Analysis | Taxi Analytics", page_icon="🗺️", layout="wide")

theme = render_sidebar_controls()
render_page_header(
    "07. Geographical Analysis",
    "Analyze pickup and drop-off zone demand, top origin-destination routes, borough volume, and zone-level fare revenue.",
)

df = require_dataset_or_stop()
df = apply_global_date_filter(df, key_prefix="geo")
if df.empty:
    st.warning("No records match the selected date filter.")
    st.stop()

has_pu_zone = "PU_Zone" in df.columns
has_do_zone = "DO_Zone" in df.columns
has_coords = {"pickup_latitude", "pickup_longitude"}.issubset(df.columns)

if not has_pu_zone and not has_do_zone and not has_coords:
    st.warning(
        "This dataset does not contain `PULocationID`, `DOLocationID`, or latitude/longitude columns required for geographical analysis."
    )
    st.stop()

top_n = st.slider("Number of Top Zones / Routes to Display", min_value=5, max_value=25, value=12)

if has_coords:
    coord_df = df[["pickup_latitude", "pickup_longitude"]].dropna()
    coord_df = coord_df[(coord_df["pickup_latitude"].between(-90, 90)) & (coord_df["pickup_longitude"].between(-180, 180))]
    if not coord_df.empty:
        sample_geo = coord_df.sample(min(3000, len(coord_df)), random_state=42)
        fig_map = px.scatter_mapbox(
            sample_geo,
            lat="pickup_latitude",
            lon="pickup_longitude",
            zoom=10,
            height=420,
            title="Pickup Coordinates Map (Sampled)",
        )
        fig_map.update_layout(mapbox_style="open-street-map", margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig_map, use_container_width=True)
else:
    st.info(
        "**Geographical Visualization Note:** Modern NYC TLC datasets use discrete `PULocationID` / `DOLocationID` zone codes rather than raw GPS coordinates. "
        "To avoid inventing coordinates, this view presents ranked zone, borough, and route charts derived from the Taxi Zone Lookup table."
    )

# Top KPIs
k1, k2, k3 = st.columns(3)
with k1:
    n_pu = int(df["PU_Zone"].nunique()) if has_pu_zone else 0
    render_kpi_card("Active Pickup Zones", f"{n_pu:,}")
with k2:
    n_do = int(df["DO_Zone"].nunique()) if has_do_zone else 0
    render_kpi_card("Active Dropoff Zones", f"{n_do:,}")
with k3:
    n_routes = int(df["route_label"].nunique()) if "route_label" in df.columns else 0
    render_kpi_card("Distinct OD Routes", f"{n_routes:,}")

# Top Pickup & Dropoff Zones
c1, c2 = st.columns(2)
with c1:
    if has_pu_zone:
        pu_agg = (
            df.groupby(["PU_Zone", "PU_Borough"], as_index=False)
            .agg(
                trip_count=("PU_Zone", "size"),
                fare_revenue=("fare_amount", "sum") if "fare_amount" in df.columns else ("PU_Zone", "size"),
            )
            .sort_values("trip_count", ascending=False)
            .head(top_n)
        )
        st.plotly_chart(
            plot_ranked_bar(pu_agg, "trip_count", "PU_Zone", f"Top {top_n} Pickup Zones by Volume", "Trips", "Pickup Zone", theme=theme),
            use_container_width=True,
        )
with c2:
    if has_do_zone:
        do_agg = (
            df.groupby(["DO_Zone", "DO_Borough"], as_index=False)
            .agg(
                trip_count=("DO_Zone", "size"),
                fare_revenue=("fare_amount", "sum") if "fare_amount" in df.columns else ("DO_Zone", "size"),
            )
            .sort_values("trip_count", ascending=False)
            .head(top_n)
        )
        st.plotly_chart(
            plot_ranked_bar(do_agg, "trip_count", "DO_Zone", f"Top {top_n} Drop-off Zones by Volume", "Trips", "Drop-off Zone", theme=theme, color="#0EA5E9"),
            use_container_width=True,
        )

# Revenue by Pickup Zone & Top Routes
c3, c4 = st.columns(2)
with c3:
    if has_pu_zone and "fare_amount" in df.columns:
        rev_zone = (
            df.groupby("PU_Zone", as_index=False)["fare_amount"]
            .sum()
            .rename(columns={"fare_amount": "fare_revenue"})
            .sort_values("fare_revenue", ascending=False)
            .head(top_n)
        )
        st.plotly_chart(
            plot_ranked_bar(rev_zone, "fare_revenue", "PU_Zone", f"Top {top_n} Pickup Zones by Metered Fare Revenue", "Fare Revenue ($)", "Pickup Zone", theme=theme, color="#0F766E"),
            use_container_width=True,
        )
with c4:
    if "route_label" in df.columns:
        route_agg = (
            df.groupby("route_label", as_index=False)
            .agg(
                trip_count=("route_label", "size"),
                avg_fare=("fare_amount", "mean") if "fare_amount" in df.columns else ("route_label", "size"),
                avg_distance=("trip_distance", "mean") if "trip_distance" in df.columns else ("route_label", "size"),
            )
            .sort_values("trip_count", ascending=False)
            .head(top_n)
        )
        st.plotly_chart(
            plot_ranked_bar(route_agg, "trip_count", "route_label", f"Top {top_n} Popular Pickup -> Drop-off Routes", "Trips", "Route", theme=theme, color="#475569"),
            use_container_width=True,
        )

# Borough Summary Table
if "PU_Borough" in df.columns:
    st.subheader("Trips and Revenue by Pickup Borough")
    boro_agg = (
        df.groupby("PU_Borough", as_index=False)
        .agg(
            trip_count=("PU_Borough", "size"),
            fare_revenue=("fare_amount", "sum") if "fare_amount" in df.columns else ("PU_Borough", "size"),
            avg_fare=("fare_amount", "mean") if "fare_amount" in df.columns else ("PU_Borough", "size"),
            avg_distance=("trip_distance", "mean") if "trip_distance" in df.columns else ("PU_Borough", "size"),
        )
        .sort_values("trip_count", ascending=False)
    )
    boro_agg["share_pct"] = (boro_agg["trip_count"] / len(df) * 100.0).round(2)
    b1, b2 = st.columns([1.0, 1.2])
    with b1:
        fig_b = px.bar(
            boro_agg,
            x="PU_Borough",
            y="trip_count",
            title="Trips by Pickup Borough",
            labels={"PU_Borough": "Borough", "trip_count": "Trips"},
            color_discrete_sequence=["#1D4ED8"],
        )
        st.plotly_chart(apply_plotly_theme(fig_b, theme), use_container_width=True)
    with b2:
        st.dataframe(boro_agg.round(2), use_container_width=True, hide_index=True)
