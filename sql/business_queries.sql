-- ============================================================================
-- RIDE-HAILING AND TAXI TRIP ANALYSIS — BUSINESS SQL QUERY LIBRARY
-- Compatible with SQLite (3.25+) and MySQL (8.0+) via SQLAlchemy
-- Tables:
--   trips       : Cleaned & feature-engineered taxi trip records
--   taxi_zones  : Official NYC TLC Taxi Zone lookup table
-- ============================================================================

-- 1. Top 10 Pickup Locations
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

-- 2. Daily Trip Volume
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

-- 3. Revenue by Weekday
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

-- 4. Average Fare by Hour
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

-- 5. Popular Pickup-Dropoff Routes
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

-- 6. Highest Revenue-Generating Locations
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

-- 7. Weekday vs Weekend Performance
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

-- 8. Running Revenue Totals (Window Function)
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

-- 9. Ranking Pickup Zones (Window Function)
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

-- 10. Unusual Trip Identification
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
