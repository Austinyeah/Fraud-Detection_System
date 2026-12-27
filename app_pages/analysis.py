import pandas as pd
import streamlit as st

from dashboard.charts import (
    amount_vs_peers_chart,
    claim_network_figure,
    component_chart,
    state_context_chart,
    timeline_chart,
)
from dashboard.components import explain_chart, plain_text, render_story
from dashboard.reports import html_report, pdf_report
from dashboard.state import require_workspace, store
from dashboard.storytelling import answer_question, build_claim_analysis, chart_meaning, report_text
from dashboard.theme import page_header

page_header(
    "Analysis",
    "Claim analysis explorer",
    "Read the story of a claim, switch explanation levels, inspect the charts chosen for this claim, and ask questions grounded in the recorded analysis.",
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
    analysis = build_claim_analysis(
        claim,
        assessment,
        claims,
        engine=workspace["engine"],
        case=store().get_case(f"CASE-{selected}"),
        source=workspace["source"],
    )

    level = st.radio(
        "Explanation level",
        ["Simple", "Investigator", "Technical"],
        horizontal=True,
    )
    render_story(analysis)

    if level == "Simple":
        simple = analysis["levels"]["simple"]
        st.subheader("Simple explanation")
        st.write(plain_text(simple["what_happened"]))
        st.write(plain_text(simple["plain_risk"]))
        st.write("What did our system discover?")
        for item in simple["what_we_discovered"]:
            st.write(f"- {plain_text(item)}")
        st.write(plain_text(simple["why_it_matters"]))
        st.write(plain_text(simple["does_this_prove_fraud"]))
        st.write("What should happen next?")
        for item in simple["what_next"]:
            st.write(f"- {plain_text(item)}")
    elif level == "Investigator":
        investigator = analysis["levels"]["investigator"]
        st.subheader("Investigator explanation")
        st.write(
            {
                "risk_category": investigator["risk_category"],
                "operational_risk_score": investigator["operational_risk_score"],
                "fraud_probability": investigator["fraud_probability"],
                "component_scores": investigator["component_scores"],
            }
        )
        for finding in investigator["findings"]:
            with st.expander(f"{finding.get('method')}: {finding.get('reason')}"):
                st.write(finding.get("evidence"))
                st.caption(finding.get("investigation", ""))
        if investigator["peer_comparison"]:
            st.write("Comparison with similar claims")
            st.write(investigator["peer_comparison"])
        st.write("Possible innocent explanations")
        for item in investigator["innocent_explanations"]:
            st.write(f"- {item}")
    else:
        technical = analysis["levels"]["technical"]
        st.subheader("Technical explanation")
        st.json(technical)

    st.subheader("How the risk score was calculated")
    weights = workspace["engine"].scoring.get("weights", {})
    components = {
        "fraud_probability": assessment["fraud_probability"],
        **assessment["component_scores"],
    }
    for name, score in components.items():
        weight = float(weights.get(name, 0))
        with st.expander(f"{name}: score {float(score):.3f}, weight {weight:.2f}"):
            st.write(
                f"This check contributed about {weight * float(score):.3f} to the review score. "
                "A higher contribution means this check influenced the review more. It does not prove fraud."
            )
    st.caption(
        f"Operational risk score {assessment['operational_risk_score']:.3f} is the weighted combination of these checks. "
        "The calibrated fraud probability is shown separately and is not the same quantity."
    )

    st.subheader("Charts chosen for this claim")
    st.caption("Charts appear only when the claim and book contain the fields needed to draw them.")
    if "risk_breakdown" in analysis["visuals"]:
        st.plotly_chart(component_chart(assessment["component_scores"]), use_container_width=True)
        explain_chart(chart_meaning("risk_breakdown", assessment))
    if "amount_vs_peers" in analysis["visuals"] and analysis["peer_comparison"]:
        peers = claims.copy()
        comparison = analysis["peer_comparison"]
        if comparison["filters"].get("incident_type") and "incident_type" in peers.columns:
            peers = peers[peers["incident_type"] == comparison["filters"]["incident_type"]]
        if comparison["filters"].get("incident_severity") and "incident_severity" in peers.columns:
            peers = peers[peers["incident_severity"] == comparison["filters"]["incident_severity"]]
        amounts = pd.to_numeric(peers["total_claim_amount"], errors="coerce").dropna()
        st.plotly_chart(
            amount_vs_peers_chart(float(comparison["claim_amount"]), amounts),
            use_container_width=True,
        )
        explain_chart(chart_meaning("amount_vs_peers", analysis))
        st.write("Similar claims used in this comparison")
        st.dataframe(
            peers[
                [column for column in ["claim_id", "incident_type", "incident_severity", "total_claim_amount", "risk_category"] if column in peers.columns]
            ].head(25),
            use_container_width=True,
            hide_index=True,
        )
    if "claim_timeline" in analysis["visuals"]:
        st.plotly_chart(
            timeline_chart(str(analysis["facts"]["policy_bind_date"]), str(analysis["facts"]["incident_date"])),
            use_container_width=True,
        )
        explain_chart(chart_meaning("claim_timeline", analysis))
    if "claim_network" in analysis["visuals"]:
        figure = claim_network_figure(selected, (assessment.get("graph") or {}).get("connected_claims") or [])
        if figure is not None:
            st.plotly_chart(figure, use_container_width=True)
            explain_chart(
                chart_meaning(
                    "claim_network",
                    {"connected_claims": (assessment.get("graph") or {}).get("connected_claims") or []},
                )
            )
            linked = [str(item).replace("claim:", "") for item in (assessment.get("graph") or {}).get("connected_claims") or []]
            st.dataframe(claims[claims["claim_id"].isin(linked)], use_container_width=True, hide_index=True)
    if "state_context" in analysis["visuals"]:
        figure = state_context_chart(claims, str(analysis["facts"]["incident_state"]))
        if figure is not None:
            st.plotly_chart(figure, use_container_width=True)
            explain_chart(chart_meaning("state_context", {"incident_state": analysis["facts"]["incident_state"]}))

    st.subheader("Compare two claims")
    other = st.selectbox("Compare with", [claim_id for claim_id in options if claim_id != selected])
    other_claim = claims[claims["claim_id"] == other].iloc[0]
    comparison_fields = [
        column
        for column in [
            "claim_id",
            "risk_category",
            "operational_risk_score",
            "fraud_probability",
            "incident_type",
            "incident_severity",
            "total_claim_amount",
            "incident_state",
            "witnesses",
            "police_report_available",
        ]
        if column in claims.columns
    ]
    st.dataframe(
        pd.DataFrame([claim[comparison_fields], other_claim[comparison_fields]]),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Ask about this analysis")
    st.caption("Answers use only this claim's recorded analysis. The assistant will say when it cannot answer from the available evidence.")
    with st.form("claim-qa"):
        question = st.text_input(
            "Question",
            placeholder="Explain this claim to me in simple English.",
        )
        submitted = st.form_submit_button("Answer", type="primary")
    if submitted and question.strip():
        st.session_state["analysis_answer_claim"] = selected
        st.session_state["analysis_answer"] = answer_question(question, analysis, assessment, workspace["engine"])
    if st.session_state.get("analysis_answer") and st.session_state.get("analysis_answer_claim") == selected:
        st.write(plain_text(st.session_state["analysis_answer"]))

    st.subheader("Download this analysis")
    report_level = {"Simple": "simple", "Investigator": "investigator", "Technical": "technical"}[level]
    st.download_button("Download text report", report_text(analysis, report_level), file_name=f"claim_{selected}_{report_level}.txt")
    st.download_button("Download HTML report", html_report(analysis, report_level), file_name=f"claim_{selected}_{report_level}.html", mime="text/html")
    st.download_button("Download PDF report", pdf_report(analysis, report_level), file_name=f"claim_{selected}_{report_level}.pdf", mime="application/pdf")
    st.info(analysis["disclaimer"])
