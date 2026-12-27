import pandas as pd
import streamlit as st

from data_requirement import display_data_requirements
from fraud_detection.cases import CaseStore
from fraud_detection.config import DEFAULT_MODEL_NAME, SUPPORTED_MODELS
from fraud_detection.engine import HybridFraudEngine
from fraud_detection.schema import validate_claims_frame

st.set_page_config(page_title="Claims Fraud Intelligence", layout="wide")
st.title("Claims Fraud Intelligence")
st.write(
    "Hybrid assessment for motor claims. Scores support investigators and do not automatically deny claims."
)

display_data_requirements()
store = CaseStore()

model_name = st.sidebar.selectbox("Supervised model", SUPPORTED_MODELS, index=SUPPORTED_MODELS.index(DEFAULT_MODEL_NAME))
uploaded_file = st.file_uploader("Upload a labeled claims CSV", type=["csv"])
load_sample = st.button("Load sample insurance_data.csv")

data = None
if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
elif load_sample or st.session_state.get("use_sample") or st.query_params.get("sample") == "1":
    st.session_state["use_sample"] = True
    data = pd.read_csv("insurance_data.csv")

if data is not None:
    validation = validate_claims_frame(data, require_target=True)
    for warning in validation.warnings:
        st.warning(warning)
    if not validation.is_valid:
        st.error("Data validation failed: " + "; ".join(validation.errors))
    else:
        cache_key = f"{model_name}:{len(data)}:{int(data['policy_number'].sum()) if 'policy_number' in data.columns else 0}"
        if st.session_state.get("engine_key") != cache_key:
            engine = HybridFraudEngine(model_name=model_name).fit(data)
            st.session_state["engine"] = engine
            st.session_state["engine_key"] = cache_key
            st.session_state["assessments"] = engine.assess(data)
        engine = st.session_state["engine"]
        assessments = st.session_state["assessments"]
        for assessment in assessments:
            if assessment["risk_category"] in {"HIGH", "MEDIUM"}:
                store.upsert_case(assessment, actor="dashboard")

        summary = pd.DataFrame(
            [
                {
                    "claim_id": item["claim_id"],
                    "risk_category": item["risk_category"],
                    "operational_risk_score": item["operational_risk_score"],
                    "fraud_probability": item["fraud_probability"],
                    "rules": item["component_scores"]["rules"],
                    "anomaly": item["component_scores"]["anomaly"],
                    "graph": item["component_scores"]["graph"],
                }
                for item in assessments
            ]
        )
        high = int((summary["risk_category"] == "HIGH").sum())
        medium = int((summary["risk_category"] == "MEDIUM").sum())
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Claims assessed", len(summary))
        col2.metric("High risk", high)
        col3.metric("Medium risk", medium)
        col4.metric("Open cases", len(store.list_cases(status="open")))

        if engine.metrics:
            st.write("### Supervised hold-out metrics")
            st.write(
                {
                    "accuracy": engine.metrics["test"]["accuracy"],
                    "precision": engine.metrics["test"]["precision"],
                    "recall": engine.metrics["test"]["recall"],
                    "f1": engine.metrics["test"]["f1"],
                    "roc_auc": engine.metrics["test"].get("roc_auc"),
                    "pr_auc": engine.metrics["test"].get("pr_auc"),
                    "brier_score": engine.metrics["test"].get("brier_score"),
                    "false_positive_rate": engine.metrics["test"].get("false_positive_rate"),
                    "false_negative_rate": engine.metrics["test"].get("false_negative_rate"),
                }
            )
            st.caption(engine.metrics["note"])

        ranked = summary.sort_values("operational_risk_score", ascending=False)
        st.write("### Ranked claims")
        st.dataframe(ranked, use_container_width=True)

        selected = st.selectbox("Review claim", ranked["claim_id"].tolist())
        chosen = next(item for item in assessments if item["claim_id"] == selected)
        st.write("### Explanation")
        st.write(f"Risk category: {chosen['risk_category']}")
        st.write(f"Operational risk score: {chosen['operational_risk_score']:.3f}")
        st.write(f"Calibrated fraud probability: {chosen['fraud_probability']:.3f}")
        for reason in chosen["explanation"]["reasons"]:
            st.write(f"- [{reason['method']}] {reason['reason']}")
        st.write("Recommended investigation steps")
        for step in chosen["explanation"]["recommended_investigation_steps"]:
            st.write(f"- {step}")
        st.info(chosen["explanation"]["disclaimer"])

        case_id = f"CASE-{selected}"
        case = store.get_case(case_id)
        if case:
            st.write(f"### Investigation case {case_id}")
            st.write({"status": case["status"], "assignee": case["assignee"], "priority": case["priority"]})
            note = st.text_area("Add investigation note")
            if st.button("Save note") and note.strip():
                store.add_note(case_id, "dashboard", note)
                st.success("Note saved")
            new_status = st.selectbox("Case status", ["open", "in_review", "closed"], index=0)
            assignee = st.text_input("Assignee", value=case.get("assignee") or "")
            if st.button("Update case"):
                store.update_case(case_id, status=new_status, assignee=assignee or None, actor="dashboard")
                st.success("Case updated")
            refreshed = store.get_case(case_id)
            if refreshed and refreshed["notes"]:
                st.write("Notes")
                st.write(refreshed["notes"])

        st.write("### Investigation queue")
        st.dataframe(pd.DataFrame(store.list_cases()), use_container_width=True)
