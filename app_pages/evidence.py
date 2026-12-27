from pathlib import Path

import streamlit as st

from dashboard.state import require_workspace
from dashboard.theme import page_header
from fraud_detection.documents import DocumentIntelligence

page_header(
    "Evidence",
    "Document and image indicators",
    "Uploaded files are hashed, type-checked, and inspected for metadata. Findings are indicators for human review.",
)

workspace = require_workspace()
if workspace:
    detector = st.session_state.setdefault("document_detector", DocumentIntelligence())
    claim_ids = workspace["claims"]["claim_id"].tolist()
    claim_id = st.selectbox("Attach evidence to claim", claim_ids)
    uploaded = st.file_uploader("Evidence file", type=["jpg", "jpeg", "png", "pdf", "txt", "csv"])
    if uploaded is not None and st.button("Analyse evidence", type="primary"):
        target_dir = Path("data") / "evidence"
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / uploaded.name
        target.write_bytes(uploaded.getbuffer())
        result = detector.assess_file(target, claim_id=claim_id)
        st.session_state.setdefault("evidence_results", []).append(
            {
                "claim_id": claim_id,
                "file": uploaded.name,
                "hash": result.file_hash,
                "score": result.document_score,
                "findings": [finding.__dict__ for finding in result.findings],
                "metadata": result.metadata,
            }
        )
        st.success("Evidence analysed")

    st.caption(
        "A document score is a warning-sign total for the uploaded file. "
        "A matching hash can mean the same file was seen before. Missing photo metadata can have an ordinary technical cause."
    )
    results = st.session_state.get("evidence_results", [])
    if not results:
        st.info("No evidence files have been analysed in this session.")
    else:
        for item in reversed(results):
            with st.expander(f"{item['claim_id']} · {item['file']} · score {item['score']:.2f}"):
                st.write({"hash": item["hash"], "metadata": item["metadata"]})
                if item["findings"]:
                    st.dataframe(item["findings"], use_container_width=True, hide_index=True)
                else:
                    st.caption("No document indicators fired.")
