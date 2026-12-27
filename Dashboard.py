import streamlit as st

from dashboard.state import sidebar_controls
from dashboard.theme import apply_theme

st.set_page_config(
    page_title="Fraud Intelligence",
    page_icon=":material/policy:",
    layout="wide",
    initial_sidebar_state="auto",
)
sidebar_controls()
apply_theme()

pages = {
    "Intelligence": [
        st.Page("app_pages/overview.py", title="Overview", icon=":material/dashboard:", default=True),
        st.Page("app_pages/analysis.py", title="Analysis", icon=":material/menu_book:"),
        st.Page("app_pages/analytics.py", title="Analytics", icon=":material/monitoring:"),
        st.Page("app_pages/network.py", title="Network", icon=":material/hub:"),
    ],
    "Operations": [
        st.Page("app_pages/claims.py", title="Claims", icon=":material/table:"),
        st.Page("app_pages/cases.py", title="Cases", icon=":material/assignment:"),
        st.Page("app_pages/investigation.py", title="Investigations", icon=":material/search:"),
        st.Page("app_pages/evidence.py", title="Evidence", icon=":material/folder:"),
        st.Page("app_pages/reports.py", title="Reports", icon=":material/description:"),
        st.Page("app_pages/activity.py", title="Activity", icon=":material/history:"),
    ],
    "Platform": [
        st.Page("app_pages/settings.py", title="Settings", icon=":material/settings:"),
    ],
}
st.navigation(pages).run()
