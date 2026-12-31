"""Automated PDF analytical report and CSV table export generator."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any

import pandas as pd
from fpdf import FPDF


def _safe_text(text: Any) -> str:
    """Sanitize text for FPDF core fonts (Latin-1 safe)."""
    s = str(text)
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2192": "->",
        "\u2022": "*",
    }
    for old, new in replacements.items():
        s = s.replace(old, new)
    return s.encode("latin-1", errors="replace").decode("latin-1")


class AnalyticsReportPDF(FPDF):
    """Custom PDF layout with clean corporate header and footer."""

    def __init__(self, dataset_label: str) -> None:
        super().__init__()
        self.dataset_label = _safe_text(dataset_label)
        self.set_auto_page_break(auto=True, margin=16)

    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "B", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 6, f"Ride-Hailing and Taxi Trip Analysis  |  Source: {self.dataset_label}", align="L")
        self.ln(7)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 8, f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  Page {self.page_no()}", align="C")

    def section_title(self, number: str, title: str) -> None:
        self.ln(3)
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(29, 78, 216)
        self.cell(0, 8, _safe_text(f"{number}. {title}"), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(203, 213, 225)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(3)
        self.set_text_color(30, 41, 59)

    def body_paragraph(self, text: str) -> None:
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(30, 41, 59)
        self.multi_cell(0, 5, _safe_text(text))
        self.ln(2)

    def add_table(self, df: pd.DataFrame, max_rows: int = 12, col_widths: list[float] | None = None) -> None:
        if df is None or df.empty:
            self.body_paragraph("No records available for this table.")
            return

        display_df = df.head(max_rows).copy()
        cols = list(display_df.columns)
        usable_width = self.w - self.l_margin - self.r_margin
        if col_widths is None or len(col_widths) != len(cols):
            widths = [usable_width / len(cols)] * len(cols)
        else:
            widths = col_widths

        # Header
        self.set_font("Helvetica", "B", 8)
        self.set_fill_color(29, 78, 216)
        self.set_text_color(255, 255, 255)
        for i, col in enumerate(cols):
            self.cell(widths[i], 6.5, _safe_text(col)[:28], border=1, fill=True, align="L")
        self.ln()

        # Rows
        self.set_font("Helvetica", "", 7.8)
        self.set_text_color(30, 41, 59)
        for row_idx, (_, row) in enumerate(display_df.iterrows()):
            if row_idx % 2 == 0:
                self.set_fill_color(248, 250, 252)
            else:
                self.set_fill_color(255, 255, 255)
            for i, col in enumerate(cols):
                val = row[col]
                if isinstance(val, float):
                    txt = f"{val:,.2f}"
                else:
                    txt = _safe_text(val)
                max_chars = max(8, int(widths[i] * 0.55))
                if len(txt) > max_chars:
                    txt = txt[: max_chars - 2] + ".."
                self.cell(widths[i], 6, txt, border=1, fill=True, align="L")
            self.ln()
        self.ln(2)


def generate_pdf_report(
    dataset_name: str,
    is_synthetic: bool,
    kpis: dict[str, Any],
    validation_summary: dict[str, Any],
    audit_df: pd.DataFrame,
    eda_tables: dict[str, pd.DataFrame],
    sql_results: dict[str, pd.DataFrame],
    insights: list[dict[str, str]],
    chart_pngs: dict[str, bytes],
) -> bytes:
    """Build a complete 11-section executive PDF analytical report and return PDF bytes."""
    pdf = AnalyticsReportPDF(dataset_name)
    pdf.add_page()

    # Cover Header Banner
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, pdf.w, 42, style="F")
    pdf.set_y(10)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 9, "RIDE-HAILING AND TAXI TRIP ANALYSIS", new_x="LMARGIN", new_y="NEXT", align="L")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(148, 163, 184)
    pdf.cell(0, 6, _safe_text(f"Analytical Intelligence Report  |  Dataset: {dataset_name}"), new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, f"Report Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}", new_x="LMARGIN", new_y="NEXT")
    pdf.set_y(48)

    if is_synthetic:
        pdf.set_fill_color(254, 243, 199)
        pdf.set_text_color(146, 64, 14)
        pdf.set_font("Helvetica", "B", 9)
        pdf.multi_cell(
            0,
            6,
            "NOTICE: This report was generated from a synthetic test dataset for demonstration and pipeline validation only. Results do not represent real NYC TLC trip findings.",
            border=1,
            fill=True,
        )
        pdf.ln(3)

    # 1. Project Introduction
    pdf.section_title("1", "Project Introduction")
    pdf.body_paragraph(
        "The Ride-Hailing and Taxi Trip Analysis platform transforms raw trip records into operational business intelligence. "
        "Built for transportation operations and academic/professional evaluation, it integrates automated data validation, "
        "transparent rule-based cleaning, derived feature engineering, exploratory data analysis, SQLite/SQLAlchemy analytical querying, "
        "and executive reporting."
    )

    # 2. Dataset Summary
    pdf.section_title("2", "Dataset Summary")
    kpi_rows = [
        {"Metric": "Source Dataset", "Value": dataset_name},
        {"Metric": "Original Loaded Records", "Value": f"{validation_summary.get('total_rows', 0):,}"},
        {"Metric": "Analyzed (Post-Cleaning) Trips", "Value": f"{kpis.get('total_trips', 0):,}"},
        {"Metric": "Columns", "Value": f"{validation_summary.get('total_columns', 0)}"},
        {"Metric": "Total Metered Fare Revenue", "Value": f"${kpis['total_fare_revenue']:,.2f}" if kpis.get("total_fare_revenue") is not None else "N/A"},
        {"Metric": "Total Collected Amount", "Value": f"${kpis['total_collected_amount']:,.2f}" if kpis.get("total_collected_amount") is not None else "N/A"},
        {"Metric": "Average Fare per Trip", "Value": f"${kpis['avg_fare']:,.2f}" if kpis.get("avg_fare") is not None else "N/A"},
        {"Metric": "Average Trip Distance", "Value": f"{kpis['avg_distance']:.2f} miles" if kpis.get("avg_distance") is not None else "N/A"},
        {"Metric": "Average Trip Duration", "Value": f"{kpis['avg_duration']:.1f} min" if kpis.get("avg_duration") is not None else "N/A"},
        {"Metric": "Total Passengers", "Value": f"{kpis['total_passengers']:,}" if kpis.get("total_passengers") is not None else "Unavailable"},
    ]
    pdf.add_table(pd.DataFrame(kpi_rows), max_rows=12, col_widths=[75, 115])

    # 3. Data Quality Report
    pdf.section_title("3", "Data Quality Report")
    pdf.body_paragraph(
        f"Overall raw dataset completeness: {validation_summary.get('completeness_pct', 0):.2f}%. "
        f"Exact duplicate rows detected: {validation_summary.get('duplicate_count', 0):,} "
        f"({validation_summary.get('duplicate_pct', 0):.2f}%)."
    )
    checks_df = validation_summary.get("checks_summary", pd.DataFrame())
    if isinstance(checks_df, pd.DataFrame) and not checks_df.empty:
        issue_rows = checks_df[checks_df["Flagged Rows"] > 0][["Category", "Check", "Flagged Rows", "Share (%)", "Severity"]]
        if issue_rows.empty:
            pdf.body_paragraph("All automated structural, numerical, and datetime validation checks passed with zero flagged rows.")
        else:
            pdf.add_table(issue_rows, max_rows=12, col_widths=[24, 80, 28, 24, 34])

    # 4. Cleaning Methodology
    pdf.section_title("4", "Cleaning Methodology & Audit Log")
    pdf.body_paragraph(
        "The cleaning engine preserves the original raw dataset and logs every rule explicitly. Suspicious records are never silently dropped; "
        "each step records original counts, flagged counts, removed counts, retained counts, and rationale."
    )
    if audit_df is not None and not audit_df.empty:
        audit_compact = audit_df[["Cleaning Step", "Original Records", "Records Flagged", "Records Removed", "Records Retained", "Action"]]
        pdf.add_table(audit_compact, max_rows=12, col_widths=[56, 24, 24, 24, 24, 38])

    # 5. EDA Results
    pdf.section_title("5", "Exploratory Data Analysis (EDA) Results")
    if "weekday" in eda_tables and not eda_tables["weekday"].empty:
        pdf.body_paragraph("Demand and metered fare revenue distribution across days of the week:")
        pdf.add_table(eda_tables["weekday"], max_rows=7)
    if "payment_summary" in eda_tables and not eda_tables["payment_summary"].empty:
        pdf.body_paragraph("Payment method breakdown (note: cash tips are generally unrecorded in TLC logs):")
        pdf.add_table(eda_tables["payment_summary"], max_rows=6)

    # 6. Key Visualizations
    pdf.section_title("6", "Key Visualizations")
    if not chart_pngs:
        pdf.body_paragraph("No chart figures available for the active dataset.")
    else:
        for title_key, img_bytes in chart_pngs.items():
            if pdf.get_y() > 210:
                pdf.add_page()
            pdf.image(io.BytesIO(img_bytes), w=175)
            pdf.ln(3)

    # 7. SQL Analysis
    pdf.section_title("7", "SQL Analysis Summary")
    pdf.body_paragraph(
        "Analytical queries were executed via SQLAlchemy against the synchronized SQLite database ('trips' and 'taxi_zones' tables)."
    )
    for q_title, res_df in list(sql_results.items())[:4]:
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.cell(0, 6, _safe_text(q_title), new_x="LMARGIN", new_y="NEXT")
        pdf.add_table(res_df, max_rows=6)

    # 8. Business Insights & 9. Recommendations
    pdf.section_title("8", "Business Insights")
    if not insights:
        pdf.body_paragraph("Insufficient data to generate automated business insights.")
    else:
        for idx, ins in enumerate(insights, start=1):
            pdf.set_font("Helvetica", "B", 9.5)
            pdf.cell(0, 6, _safe_text(f"Insight {idx}: {ins['topic']}"), new_x="LMARGIN", new_y="NEXT")
            pdf.body_paragraph(
                f"Observation: {ins['observation']}\n"
                f"Supporting Metric: {ins['metric']}\n"
                f"Interpretation: {ins['interpretation']}"
            )

    pdf.section_title("9", "Strategic Recommendations (Suggested Actions)")
    pdf.body_paragraph(
        "Note: Recommendations below are descriptive operational suggestions derived from observed trip patterns and correlations, "
        "not proven causal findings."
    )
    for idx, ins in enumerate(insights, start=1):
        pdf.body_paragraph(f"{idx}. [{ins['topic']}] {ins['recommendation']}")

    # 10. Limitations
    pdf.section_title("10", "Analytical Limitations")
    pdf.body_paragraph(
        "* Standard NYC TLC records do not include driver supply counts or unfulfilled ride requests, so demand figures reflect fulfilled trips only.\n"
        "* Cash tips are generally unrecorded in taximeter logs, making tip comparisons skewed toward electronic card payments.\n"
        "* Zone-level geography relies on LocationID lookup tables; street-level GPS coordinates are not included in modern NYC TLC releases.\n"
        "* Metered fare revenue (fare_amount) is separated from passenger surcharges, tolls, taxes, and driver tips (total_amount)."
    )

    # 11. Conclusion
    pdf.section_title("11", "Conclusion")
    pdf.body_paragraph(
        "By combining automated quality validation, auditable data cleaning, derived operational metrics, SQL querying, and interactive visual "
        "analytics, this platform provides a reproducible foundation for transportation demand planning, revenue monitoring, and anomaly auditing."
    )

    return bytes(pdf.output())


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize any DataFrame to UTF-8 CSV bytes for Streamlit download buttons."""
    return df.to_csv(index=False).encode("utf-8")
