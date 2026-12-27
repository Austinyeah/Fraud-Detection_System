import pandas as pd
import streamlit as st

from dashboard.state import require_workspace
from dashboard.theme import page_header
from fraud_detection.config import REQUIRED_TRAINING_COLUMNS

page_header(
    "Settings",
    "Workspace configuration",
    "Model selection and theme are controlled from the sidebar. This page documents the data contract and operating limits.",
)

st.caption(
    "These settings describe how the console is allowed to work. "
    "They do not change a claim into a fraud finding. Review thresholds decide which claims a person should look at."
)
st.subheader("Required training columns")
st.dataframe(pd.DataFrame({"column": list(REQUIRED_TRAINING_COLUMNS)}), use_container_width=True, hide_index=True)
st.subheader("Operating limits")
for item in [
    "The dashboard scores motor-claim tables. Health, life, and property workflows are not implemented.",
    "A high risk score is not proof of fraud and must not auto-deny a claim.",
    "Confirmed fraud, recoveries, and savings are not stored, so they are not displayed as metrics.",
    "API authentication uses FRAUD_API_KEYS. The Streamlit workspace is a local investigator console.",
]:
    st.write(f"- {item}")
workspace = require_workspace()
if workspace:
    st.subheader("Current engine")
    st.dataframe(
        pd.DataFrame(
            [
                {"setting": "model", "value": workspace["engine"].model_name},
                {"setting": "high threshold", "value": workspace["engine"].review_thresholds["high"]},
                {"setting": "medium threshold", "value": workspace["engine"].review_thresholds["medium"]},
                {"setting": "source", "value": workspace["source"]},
                {"setting": "claims", "value": len(workspace["claims"])},
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )
