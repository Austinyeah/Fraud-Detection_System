import json

import streamlit as st

from dashboard.metrics import period_comparison, portfolio_metrics
from dashboard.reports import html_report, pdf_report
from dashboard.state import require_workspace, store
from dashboard.components import plain_text
from dashboard.storytelling import build_claim_analysis, portfolio_story, report_text
from dashboard.theme import page_header

page_header(
    "Reports",
    "Plain-language and technical reports",
    "Managers can read the executive summary. Investigators can download the full evidence and technical detail.",
)

workspace = require_workspace()
if workspace:
    metrics = portfolio_metrics(workspace["claims"], workspace["cases"])
    comparison = period_comparison(workspace["claims"])
    st.subheader("Executive summary")
    st.write(plain_text(portfolio_story(metrics, comparison, workspace["source"])))
    st.caption("Confirmed fraud, recoveries, and savings are unavailable because the case store does not record those outcomes.")
    st.download_button(
        "Download portfolio metrics",
        json.dumps(metrics, indent=2),
        file_name="portfolio_metrics.json",
        mime="application/json",
    )

    claims = workspace["claims"].sort_values("operational_risk_score", ascending=False)
    selected = st.selectbox("Claim report", claims["claim_id"].tolist())
    claim = claims[claims["claim_id"] == selected].iloc[0]
    assessment = next(item for item in workspace["assessments"] if item["claim_id"] == selected)
    analysis = build_claim_analysis(
        claim,
        assessment,
        claims,
        engine=workspace["engine"],
        case=store().get_case(f"CASE-{selected}"),
        source=workspace["source"],
    )
    level = st.radio("Report level", ["simple", "investigator", "technical"], horizontal=True)
    st.text(report_text(analysis, level))
    st.download_button("Download text report", report_text(analysis, level), file_name=f"claim_{selected}_{level}.txt")
    st.download_button("Download HTML report", html_report(analysis, level), file_name=f"claim_{selected}_{level}.html", mime="text/html")
    st.download_button("Download PDF report", pdf_report(analysis, level), file_name=f"claim_{selected}_{level}.pdf", mime="application/pdf")
    st.download_button(
        "Download technical JSON",
        json.dumps({"analysis": analysis, "assessment": assessment}, indent=2, default=str),
        file_name=f"investigation_{selected}.json",
        mime="application/json",
    )
