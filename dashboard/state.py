"""Session state, scoring cache, and sidebar controls."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.metrics import join_claims
from fraud_detection.cases import CaseStore
from fraud_detection.config import DEFAULT_MODEL_NAME, SUPPORTED_MODELS
from fraud_detection.engine import HybridFraudEngine
from fraud_detection.schema import validate_claims_frame

SAMPLE_PATH = Path("insurance_data.csv")


def store() -> CaseStore:
    return CaseStore()


def sidebar_controls() -> None:
    st.sidebar.markdown("**Fraud Intelligence**")
    st.sidebar.caption("Investigation support only. Scores do not deny claims.")
    model_name = st.sidebar.selectbox(
        "Supervised model",
        SUPPORTED_MODELS,
        index=SUPPORTED_MODELS.index(st.session_state.get("model_name", DEFAULT_MODEL_NAME)),
    )
    st.session_state["model_name"] = model_name
    uploaded = st.sidebar.file_uploader("Upload labeled claims CSV", type=["csv"])
    if uploaded is not None:
        st.session_state["claims_source"] = "upload"
        st.session_state["claims_frame"] = pd.read_csv(uploaded)
    if st.sidebar.button("Load sample book", use_container_width=True):
        st.session_state["claims_source"] = "sample"
        st.session_state["claims_frame"] = pd.read_csv(SAMPLE_PATH)
    if st.query_params.get("sample") == "1" and "claims_frame" not in st.session_state:
        st.session_state["claims_source"] = "sample"
        st.session_state["claims_frame"] = pd.read_csv(SAMPLE_PATH)
    source = st.session_state.get("claims_source")
    if source == "sample":
        st.sidebar.caption("Loaded demonstration file: insurance_data.csv")
    elif source == "upload":
        st.sidebar.caption("Loaded uploaded claims file")
    else:
        st.sidebar.caption("No claims book loaded")


def score_loaded_claims() -> dict | None:
    frame = st.session_state.get("claims_frame")
    if frame is None:
        return None
    validation = validate_claims_frame(frame, require_target=True)
    if not validation.is_valid:
        return {"error": "; ".join(validation.errors), "warnings": validation.warnings}

    model_name = st.session_state.get("model_name", DEFAULT_MODEL_NAME)
    cache_key = f"{model_name}:{len(frame)}:{int(pd.to_numeric(frame['policy_number'], errors='coerce').fillna(0).sum()) if 'policy_number' in frame.columns else 0}"
    if st.session_state.get("engine_key") != cache_key:
        try:
            with st.spinner("Fitting the hybrid engine and scoring the loaded book..."):
                engine = HybridFraudEngine(model_name=model_name).fit(frame)
                assessments = engine.assess(frame)
                case_store = store()
                for assessment in assessments:
                    if assessment["risk_category"] in {"HIGH", "MEDIUM"}:
                        case_store.upsert_case(assessment, actor="dashboard")
        except Exception as exc:  # noqa: BLE001 - surface scoring failures in the UI
            return {"error": f"Scoring failed: {exc}", "warnings": validation.warnings}
        st.session_state["engine"] = engine
        st.session_state["engine_key"] = cache_key
        st.session_state["assessments"] = assessments
    engine = st.session_state["engine"]
    assessments = st.session_state["assessments"]
    claims = join_claims(frame, assessments)
    return {
        "claims": claims,
        "raw": frame,
        "assessments": assessments,
        "engine": engine,
        "cases": store().list_cases(),
        "warnings": validation.warnings,
        "source": st.session_state.get("claims_source", "unknown"),
    }


def require_workspace() -> dict | None:
    workspace = score_loaded_claims()
    if workspace is None:
        st.info("Load the sample book or upload a labeled claims CSV to populate this workspace.")
        return None
    if workspace.get("error"):
        message = workspace["error"]
        st.error(message if str(message).startswith("Scoring failed") else "Data validation failed: " + message)
        return None
    for warning in workspace.get("warnings", []):
        st.caption(warning)
    if workspace.get("source") == "sample":
        st.caption("Demonstration data: public sample file insurance_data.csv. Figures describe this loaded book only.")
    return workspace
