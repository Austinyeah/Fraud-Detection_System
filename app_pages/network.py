import streamlit as st

from dashboard.charts import network_figure
from dashboard.components import unavailable
from dashboard.metrics import network_edges
from dashboard.state import require_workspace
from dashboard.theme import page_header
from fraud_detection.graph import summarize_networks

page_header(
    "Network intelligence",
    "Shared claim attributes",
    "Links are built from policy, ZIP, vehicle identity, and incident location. A connection is an investigation lead, not proof of a fraud ring.",
)

workspace = require_workspace()
if workspace:
    assessments = workspace["assessments"]
    edges = network_edges(assessments)
    summary = summarize_networks([item.get("graph") or {} for item in assessments])
    if edges.empty:
        unavailable(
            "No repeated attributes in this book",
            "The sample file has unique incident locations and unique policy numbers. Vehicle identity and ZIP repeats can still appear.",
        )
    else:
        st.metric("Shared-attribute links", len(edges))
        figure = network_figure(edges)
        if figure is not None:
            st.plotly_chart(figure, use_container_width=True)
        st.dataframe(edges, use_container_width=True, hide_index=True)
    if summary["repeated_attributes"]:
        st.subheader("Most repeated attributes")
        st.dataframe(summary["repeated_attributes"], use_container_width=True, hide_index=True)
