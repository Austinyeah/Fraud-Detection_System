import json

import streamlit as st

from dashboard.metrics import portfolio_metrics
from dashboard.state import require_workspace, store
from dashboard.theme import page_header

page_header(
    "Reports",
    "Investigation and portfolio reports",
    "Exports contain scored results and case records from the current workspace.",
)

workspace = require_workspace()
if workspace:
    metrics = portfolio_metrics(workspace["claims"], workspace["cases"])
    st.subheader("Portfolio snapshot")
    st.json(
        {
            "source": workspace["source"],
            "metrics": metrics,
            "unavailable": [
                "confirmed_fraud_cases",
                "confirmed_fraud_amount",
                "recovered_amount",
                "estimated_fraud_prevented",
            ],
        }
    )
    st.download_button(
        "Download portfolio metrics",
        json.dumps(metrics, indent=2),
        file_name="portfolio_metrics.json",
        mime="application/json",
    )

    claims = workspace["claims"].sort_values("operational_risk_score", ascending=False)
    selected = st.selectbox("Investigation report claim", claims["claim_id"].tolist())
    assessment = next(item for item in workspace["assessments"] if item["claim_id"] == selected)
    case = store().get_case(f"CASE-{selected}")
    report = {
        "claim_id": selected,
        "assessment": assessment,
        "case": case,
        "disclaimer": assessment["explanation"]["disclaimer"],
    }
    st.download_button(
        "Download investigation report",
        json.dumps(report, indent=2, default=str),
        file_name=f"investigation_{selected}.json",
        mime="application/json",
    )
    st.json(report)
