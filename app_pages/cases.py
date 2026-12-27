import pandas as pd
import streamlit as st

from dashboard.components import paginated_table
from dashboard.state import require_workspace, store
from dashboard.theme import page_header

page_header(
    "Cases",
    "Investigation queue",
    "Medium and high risk claims open a human-review case. Closing a case records an investigation status, not a confirmed fraud finding.",
)

workspace = require_workspace()
if workspace:
    cases = store().list_cases()
    if not cases:
        st.info("No investigation cases are open. Score a claims book to create the review queue.")
    else:
        frame = pd.DataFrame(cases)
        status = st.multiselect("Status", ["open", "in_review", "closed"], default=["open", "in_review"])
        priority = st.multiselect("Priority", ["HIGH", "MEDIUM"], default=["HIGH", "MEDIUM"])
        filtered = frame[frame["status"].isin(status) & frame["priority"].isin(priority)]
        display = filtered[
            [
                column
                for column in [
                    "case_id",
                    "claim_id",
                    "status",
                    "priority",
                    "assignee",
                    "operational_risk_score",
                    "updated_at",
                ]
                if column in filtered.columns
            ]
        ].copy()
        if "operational_risk_score" in display.columns:
            display["operational_risk_score"] = display["operational_risk_score"].map(lambda value: round(float(value), 3))
        st.caption(
            f"{len(display)} cases match the current filters. "
            "Open and in-review cases still need a person to check the claim. "
            "A closed case means the investigation workflow ended. It does not mean fraud was confirmed."
        )
        paginated_table(display, key="cases")
        if not display.empty:
            selected = st.selectbox("Open investigation", display["claim_id"].tolist())
            if st.button("Go to investigation"):
                st.session_state["selected_claim"] = selected
                st.switch_page("app_pages/investigation.py")
