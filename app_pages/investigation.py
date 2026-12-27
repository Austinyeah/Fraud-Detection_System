import pandas as pd
import streamlit as st

from dashboard.charts import component_chart
from dashboard.components import explain_chart, metric_row, money, plain_text, render_story
from dashboard.state import require_workspace, store
from dashboard.storytelling import build_claim_analysis, chart_meaning
from dashboard.theme import page_header, risk_label


def _fields(claim: pd.Series, keys: list[str]) -> pd.DataFrame:
    rows = []
    for key in keys:
        if key not in claim:
            continue
        value = claim.get(key)
        if pd.isna(value):
            display = ""
        elif isinstance(value, pd.Timestamp):
            display = str(value.date())
        elif hasattr(value, "item"):
            display = str(value.item())
        else:
            display = str(value)
        rows.append({"field": key, "value": display})
    return pd.DataFrame(rows)

page_header(
    "Investigations",
    "Claim investigation workspace",
    "Review why a claim was flagged, inspect the source record, and keep the case in human review.",
)

workspace = require_workspace()
if workspace:
    claims = workspace["claims"].sort_values("operational_risk_score", ascending=False)
    default_claim = st.session_state.get("selected_claim", claims.iloc[0]["claim_id"])
    options = claims["claim_id"].tolist()
    selected = st.selectbox("Claim", options, index=options.index(default_claim) if default_claim in options else 0)
    st.session_state["selected_claim"] = selected
    claim = claims[claims["claim_id"] == selected].iloc[0]
    assessment = next(item for item in workspace["assessments"] if item["claim_id"] == selected)
    case_id = f"CASE-{selected}"
    case = store().get_case(case_id)

    amount = claim["total_claim_amount"] if "total_claim_amount" in claim and pd.notna(claim.get("total_claim_amount")) else None
    st.markdown(f"Risk {risk_label(assessment['risk_category'])}", unsafe_allow_html=True)
    metric_row(
        [
            ("Operational risk", f"{assessment['operational_risk_score']:.3f}", "Weighted hybrid score used for review bands"),
            ("Fraud probability", f"{assessment['fraud_probability']:.3f}", "Calibrated supervised model output"),
            ("Claimed amount", money(float(amount) if amount is not None else None), "total_claim_amount from the loaded file"),
        ]
    )

    analysis = build_claim_analysis(
        claim,
        assessment,
        claims,
        engine=workspace["engine"],
        case=case,
        source=workspace["source"],
    )
    story, overview, risk, evidence, workflow = st.tabs(
        ["Story", "Claim overview", "Risk assessment", "Evidence", "Workflow"]
    )

    with story:
        render_story(analysis)
        st.write(plain_text(analysis["levels"]["simple"]["does_this_prove_fraud"]))
        if st.button("Open full analysis explorer"):
            st.switch_page("app_pages/analysis.py")

    with overview:
        left, right = st.columns(2)
        with left:
            st.markdown("**Policy and claimant fields**")
            st.dataframe(_fields(claim, [
                "policy_number",
                "policy_bind_date",
                "policy_state",
                "policy_csl",
                "months_as_customer",
                "insured_zip",
                "insured_occupation",
                "insured_education_level",
            ]), use_container_width=True, hide_index=True)
        with right:
            st.markdown("**Incident and quantum**")
            st.dataframe(_fields(claim, [
                "incident_date",
                "incident_type",
                "collision_type",
                "incident_severity",
                "incident_state",
                "incident_city",
                "incident_hour_of_the_day",
                "witnesses",
                "police_report_available",
                "injury_claim",
                "property_claim",
                "vehicle_claim",
                "total_claim_amount",
            ]), use_container_width=True, hide_index=True)
        if "fraud_reported" in claim:
            st.caption(
                f"Dataset label fraud_reported={claim['fraud_reported']}. This is a file label, not an investigation finding."
            )

    with risk:
        st.plotly_chart(component_chart(assessment["component_scores"]), use_container_width=True)
        explain_chart(chart_meaning("risk_breakdown", assessment))
        st.write("Contributing factors")
        for reason in assessment["explanation"]["reasons"]:
            with st.expander(f"{reason['method']}: {reason['reason']}"):
                st.write(reason.get("evidence"))
                st.caption(reason.get("investigation", ""))
        st.write("Recommended investigation steps")
        for step in assessment["explanation"]["recommended_investigation_steps"]:
            st.write(f"- {step}")
        st.info(assessment["explanation"]["disclaimer"])
        graph = assessment.get("graph") or {}
        if graph.get("connected_claims"):
            st.write("Linked claims")
            st.write(graph["connected_claims"])
        else:
            st.caption("No shared-attribute links were found for this claim.")

    with evidence:
        document_reasons = [reason for reason in assessment["explanation"]["reasons"] if reason["method"] == "documents"]
        if document_reasons:
            for reason in document_reasons:
                st.write(reason["reason"])
        else:
            st.info("No evidence files were attached to this assessment. Use Evidence review to hash and inspect uploaded files.")
        st.caption("Document findings are indicators for human review, not proof of forgery or AI generation.")

    with workflow:
        if case is None:
            st.info("This claim is below the automatic case threshold. LOW risk claims stay in standard handling unless an investigator opens a review from the scored register.")
        else:
            st.write({"case_id": case_id, "status": case["status"], "assignee": case["assignee"], "priority": case["priority"]})
            note = st.text_area("Investigation note")
            if st.button("Save note", type="primary") and note.strip():
                store().add_note(case_id, "dashboard", note)
                st.success("Note saved")
            status = st.selectbox("Case status", ["open", "in_review", "closed"], index=["open", "in_review", "closed"].index(case["status"]))
            assignee = st.text_input("Assignee", value=case.get("assignee") or "")
            if st.button("Update case"):
                store().update_case(case_id, status=status, assignee=assignee or None, actor="dashboard")
                st.success("Case updated")
            refreshed = store().get_case(case_id)
            if refreshed and refreshed["notes"]:
                st.write("Notes")
                st.dataframe(refreshed["notes"], use_container_width=True, hide_index=True)
            else:
                st.caption("No notes recorded yet.")
