import streamlit as st

from dashboard.charts import amount_chart, indicator_chart, risk_distribution, state_chart, trend_chart
from dashboard.components import unavailable
from dashboard.metrics import rule_indicator_counts
from dashboard.state import require_workspace
from dashboard.theme import page_header

page_header(
    "Analytics",
    "Fraud pattern analysis",
    "Charts use scored claims from the loaded book. They describe this file, not a national fraud rate.",
)

workspace = require_workspace()
if workspace:
    claims = workspace["claims"]
    risk_filter = st.multiselect("Risk category", ["HIGH", "MEDIUM", "LOW"], default=["HIGH", "MEDIUM", "LOW"])
    filtered = claims[claims["risk_category"].isin(risk_filter)]
    if filtered.empty:
        st.info("No claims match the selected risk categories.")
    else:
        st.plotly_chart(risk_distribution(filtered), use_container_width=True)
        trend = trend_chart(filtered)
        if trend is None:
            unavailable("Time series unavailable", "incident_date is missing or unusable.")
        else:
            st.plotly_chart(trend, use_container_width=True)
        geo = state_chart(filtered)
        if geo is None:
            unavailable("Geographic view unavailable", "incident_state is not present. Street-level locations in the sample file are unique and are not mapped.")
        else:
            st.plotly_chart(geo, use_container_width=True)
        amounts = amount_chart(filtered)
        if amounts is not None:
            st.plotly_chart(amounts, use_container_width=True)
        indicators = indicator_chart(rule_indicator_counts(workspace["assessments"]))
        if indicators is not None:
            st.plotly_chart(indicators, use_container_width=True)

        if "incident_type" in filtered.columns:
            st.subheader("Incident type by risk category")
            crosstab = (
                filtered.groupby(["incident_type", "risk_category"])
                .size()
                .reset_index(name="claims")
            )
            st.dataframe(crosstab, use_container_width=True, hide_index=True)

        engine = workspace["engine"]
        if engine.metrics:
            st.subheader("Supervised hold-out metrics")
            st.caption(engine.metrics["note"])
            st.dataframe(
                {
                    "metric": list(engine.metrics["test"].keys()),
                    "value": [engine.metrics["test"][key] for key in engine.metrics["test"]],
                },
                use_container_width=True,
                hide_index=True,
            )
