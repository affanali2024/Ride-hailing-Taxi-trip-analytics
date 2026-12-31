"""Page 9: Data-Backed Business Insights & Recommendations."""

from __future__ import annotations

import streamlit as st

from src.analytics import compute_kpis, generate_business_insights
from src.ui_components import (
    apply_global_date_filter,
    render_page_header,
    render_sidebar_controls,
    require_dataset_or_stop,
)

st.set_page_config(page_title="Business Insights | Taxi Analytics", page_icon="💡", layout="wide")

render_sidebar_controls()
render_page_header(
    "09. Business Insights & Operational Recommendations",
    "Automated, data-backed observations computed directly from the active dataset. Recommendations are explicitly labeled as analytical suggestions rather than proven causal findings.",
)

df = require_dataset_or_stop()
df = apply_global_date_filter(df, key_prefix="insights")
if df.empty:
    st.warning("No records match the selected date filter.")
    st.stop()

kpis = compute_kpis(df)
insights = generate_business_insights(df)

st.info(
    "**Analytical Integrity Principle:** Every insight below is dynamically derived from the uploaded dataset "
    f"({kpis['total_trips']:,} analyzed trips). Correlation and descriptive patterns do not establish causation; "
    "all action items are presented as **Suggested Actions** for operational testing."
)

if not insights:
    st.warning("Insufficient columns or records to generate structured business insights.")
    st.stop()

for idx, item in enumerate(insights, start=1):
    st.markdown(
        f"""
        <div class="insight-card">
            <h4 style="margin-top: 0; margin-bottom: 8px;">{idx}. {item['topic']}</h4>
            <p style="margin-bottom: 6px;"><strong>1. Observation:</strong> {item['observation']}</p>
            <p style="margin-bottom: 6px;"><strong>2. Supporting Metric:</strong> <code>{item['metric']}</code></p>
            <p style="margin-bottom: 6px;"><strong>3. Business Interpretation:</strong> {item['interpretation']}</p>
            <p style="margin-bottom: 0;"><strong>4. Recommended Action:</strong> {item['recommendation']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
