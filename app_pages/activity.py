import streamlit as st

from dashboard.state import store
from dashboard.theme import page_header

page_header(
    "Activity",
    "Audit trail",
    "Append-only events from assessment, case updates, and investigation notes.",
)

events = store().list_audit(limit=200)
if not events:
    st.info("No audit events recorded yet. Score a claims book to open cases and write the first events.")
else:
    actor = st.multiselect("Actor", sorted({event["actor"] for event in events}))
    action = st.multiselect("Action", sorted({event["action"] for event in events}))
    filtered = events
    if actor:
        filtered = [event for event in filtered if event["actor"] in actor]
    if action:
        filtered = [event for event in filtered if event["action"] in action]
    st.caption(
        f"Showing {len(filtered)} recorded events. "
        "Each row is something the system or an investigator did, such as opening a case or adding a note. "
        "The log does not decide whether a claim is fraudulent."
    )
    st.dataframe(filtered, use_container_width=True, hide_index=True)
