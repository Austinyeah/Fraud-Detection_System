import streamlit as st

from dashboard.components import paginated_table
from dashboard.state import require_workspace
from dashboard.theme import page_header

page_header(
    "Claims",
    "Assessed claims register",
    "Search, filter, and sort the scored book. Open a claim from Investigations to review evidence and case actions.",
)

workspace = require_workspace()
if workspace:
    claims = workspace["claims"].copy()
    filters = st.columns(4)
    query = filters[0].text_input("Search claim or policy", "")
    risk = filters[1].selectbox("Risk category", ["All", "HIGH", "MEDIUM", "LOW"])
    states = ["All"] + (sorted(claims["incident_state"].dropna().astype(str).unique()) if "incident_state" in claims.columns else [])
    state = filters[2].selectbox("Incident state", states)
    sort_by = filters[3].selectbox(
        "Sort by",
        [column for column in ["operational_risk_score", "fraud_probability", "total_claim_amount", "incident_date"] if column in claims.columns],
    )

    filtered = claims if risk == "All" else claims[claims["risk_category"] == risk]
    if query:
        mask = filtered["claim_id"].astype(str).str.contains(query, case=False, na=False)
        if "policy_number" in filtered.columns:
            mask = mask | filtered["policy_number"].astype(str).str.contains(query, case=False, na=False)
        filtered = filtered[mask]
    if state != "All":
        filtered = filtered[filtered["incident_state"].astype(str) == state]
    filtered = filtered.sort_values(sort_by, ascending=False)

    display_columns = [
        column
        for column in [
            "claim_id",
            "risk_category",
            "operational_risk_score",
            "fraud_probability",
            "incident_date",
            "incident_type",
            "incident_severity",
            "incident_state",
            "total_claim_amount",
            "fraud_reported",
        ]
        if column in filtered.columns
    ]
    st.caption(
        f"This table shows {len(filtered)} scored claims. "
        "Risk category is a review group, not a fraud finding. "
        "Operational risk is the hybrid review score. Fraud probability is the calibrated model output."
    )
    paginated_table(filtered[display_columns], key="claims")
    st.download_button(
        "Download filtered claims",
        filtered[display_columns].to_csv(index=False),
        file_name="filtered_claims.csv",
        mime="text/csv",
    )
