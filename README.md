# Ride-Hailing and Taxi Trip Analysis

An interactive, end-to-end data analytics platform built with **Python**, **Pandas**, **Streamlit**, **Plotly**, **Matplotlib/Seaborn**, **SQLAlchemy**, and **SQLite** (with optional **MySQL** compatibility) for transportation operations analysis and HCL academic/professional project evaluation.

---

## Project Objective

Convert raw taxi trip records (NYC Yellow Taxi Trip Records schema) into actionable business intelligence across:
- **Trip demand patterns** (hourly, daily, weekday vs. weekend, monthly, heatmaps)
- **Revenue & fare behavior** (separating metered `fare_amount` from tips, taxes, tolls, surcharges, and `total_amount`)
- **Operational performance** (trip distance, duration, average speed, fare per mile)
- **Geographical demand hotspots** (using the NYC TLC Taxi Zone Lookup table)
- **SQL-driven analytics** (10 structured analytical queries + custom read-only SQL explorer)
- **Data quality & transparent cleaning** (non-destructive raw preservation + step-by-step audit logging)
- **Automated reporting** (11-section downloadable PDF report and CSV exports)

---

## Application Architecture

```
Raw Dataset (CSV / Parquet)
        │
        ▼
Data Upload & Schema Normalization (src/data_loader.py)
        │
        ▼
Data Validation Engine (src/data_validator.py)
        │
        ▼
Transparent Data Cleaning Engine (src/data_cleaner.py)
        │
        ▼
Feature Engineering & Zone Enrichment (src/feature_engineering.py)
        │
        ├──────────────────────────────┐
        ▼                              ▼
Python EDA (src/analytics.py)    SQL Engine (src/sql_engine.py)
        │                              │
        └──────────────┬───────────────┘
                       ▼
        Visualization Engine (src/visualizations.py)
                       │
                       ▼
        10-Page Interactive Streamlit Dashboard (app.py + pages/)
                       │
                       ▼
        Business Insights & PDF/CSV Reports (src/report_generator.py)
```

---

## Project Structure

```
ride_hailing_analytics/
│
├── app.py                              # Home & Data Ingestion Hub
├── pages/
│   ├── 01_Executive_Overview.py        # Dynamic KPIs & executive trends
│   ├── 02_Data_Explorer.py             # Schema, missingness, duplicates, stats & filter/export
│   ├── 03_Data_Cleaning.py             # Configurable rules & transparent cleaning audit log
│   ├── 04_Demand_Analysis.py           # Hourly, weekday, monthly, weekend & heatmap demand
│   ├── 05_Revenue_Analysis.py          # Metered fare vs tips/taxes/tolls & payment behavior
│   ├── 06_Trip_Analysis.py             # Distance, duration, speed, fare/mile & anomalies
│   ├── 07_Geographical_Analysis.py     # Zone rankings, routes & borough breakdown
│   ├── 08_SQL_Analysis.py              # 10 SQLite/SQLAlchemy business queries + SQL editor
│   ├── 09_Business_Insights.py         # Data-backed observations & suggested actions
│   └── 10_Report_Generator.py          # 11-section PDF report & CSV table exports
├── src/
│   ├── data_loader.py
│   ├── data_validator.py
│   ├── data_cleaner.py
│   ├── feature_engineering.py
│   ├── analytics.py
│   ├── sql_engine.py
│   ├── visualizations.py
│   ├── report_generator.py
│   ├── sample_data.py
│   └── ui_components.py
├── data/
│   ├── raw/                            # Synthetic CSV/Parquet test datasets
│   ├── processed/                      # Local SQLite DB generated at runtime
│   └── lookup/taxi_zone_lookup.csv     # Bundled NYC TLC Taxi Zone lookup table
├── sql/
│   └── business_queries.sql            # Portable SQL query library
├── reports/
├── assets/                             # Application screenshots
├── tests/
│   └── test_pipeline.py                # Automated pytest suite
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Obtaining Official NYC Yellow Taxi Data

1. Visit the official NYC Taxi & Limousine Commission (TLC) trip record portal:
   **https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page**
2. Download a monthly **Yellow Taxi Trip Records (Parquet)** file (e.g., `yellow_tripdata_2024-01.parquet`) and, optionally, the **Taxi Zone Lookup Table (CSV)**.
3. Upload the downloaded file directly in the **Home** page (`app.py`).
4. For modest laptops, use the built-in **Laptop Memory Guard** dropdown (`Sample 100,000 rows` or `Sample 50,000 rows`) when processing multi-million-row monthly files.

> **Testing Note:** A small **synthetic test dataset** (`data/raw/synthetic_nyc_taxi_sample.csv` and `.parquet`) is included solely for pipeline testing and demonstration. The UI explicitly labels synthetic data whenever loaded and never presents synthetic metrics as real NYC TLC findings.

---

## Local Installation & Running Instructions

### 1. Clone / Navigate to Project Folder
```bash
cd ride_hailing_analytics
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Run Automated Tests
```bash
python -m pytest -v
```

### 4. Launch the Streamlit Application
```bash
streamlit run app.py
```
The dashboard will open in your browser at `http://localhost:8501`.

---

## Optional MySQL Compatibility

By default, **08. SQL Analysis** synchronizes active records into SQLite (`data/processed/taxi_analytics.db`).
To run queries against a MySQL 8.0+ server, expand **Database Connection Settings** on Page 08 and supply a SQLAlchemy URL:
```text
mysql+pymysql://<username>:<password>@<host>:3306/<database_name>
```

---

## Application Screenshots & HCL Project Report

All 16 live screenshots captured from the running Streamlit application are stored in `assets/`:
- `assets/01_home_data_hub.png` & `assets/01b_upload_validation.png` — Data Ingestion Hub & Initial Validation
- `assets/02_executive_overview.png` — Executive KPIs & Daily/Revenue Trends
- `assets/02b_data_explorer.png` — Interactive Data Explorer
- `assets/03_data_cleaning.png` — Transparent Cleaning Audit Log
- `assets/04_demand_analysis.png` & `assets/04b_demand_heatmap.png` — Demand Analysis & Hour-Weekday Heatmap
- `assets/05_revenue_analysis.png` & `assets/05b_payment_analysis.png` — Revenue Breakdown & Payment Behavior
- `assets/06_trip_analysis.png` & `assets/06b_trip_scatter_anomalies.png` — Trip Distributions & Unusual Trip Audit
- `assets/07_geographical_analysis.png` & `assets/07b_geographical_borough.png` — Zone Rankings, Routes & Borough Summary
- `assets/08_sql_analysis.png` — SQL Business Analysis
- `assets/09_business_insights.png` — Automated Business Insights
- `assets/10_report_generator.png` — Automated PDF & CSV Report Generator

Compiled academic submission reports (with embedded screenshots) are available in `reports/`:
- `reports/HCL_Project_Report_Amaan_Raza.docx` (editable Word format)
- `reports/HCL_Project_Report_Amaan_Raza.pdf` (PDF summary with screenshots)
