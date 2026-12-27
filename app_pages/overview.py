import streamlit as st

from dashboard.charts import amount_chart, indicator_chart, risk_distribution, trend_chart
from dashboard.components import explain_chart, metric_row, money, plain_text, unavailable
from dashboard.metrics import period_comparison, portfolio_metrics, rule_indicator_counts
from dashboard.state import require_workspace, store
from dashboard.storytelling import chart_meaning, portfolio_story
from dashboard.theme import page_header

page_header(
    "Executive overview",
    "Claims and fraud intelligence",
    "Operational picture of the loaded motor-claims book. Risk scores support investigators and do not confirm fraud.",
)

workspace = require_workspace()
if workspace:
    claims = workspace["claims"]
    metrics = portfolio_metrics(claims, workspace["cases"])
    comparison = period_comparison(claims)

    st.subheader("What this book shows")
    st.write(plain_text(portfolio_story(metrics, comparison, workspace["source"])))

    metric_row(
        [
            ("Claims assessed", f"{metrics['claims_assessed']:,}", "Rows scored by the hybrid engine"),
            ("High risk", f"{metrics['high_risk']:,}", "Operational review band, not confirmed fraud"),
            ("Medium risk", f"{metrics['medium_risk']:,}", "Operational review band"),
            ("Low risk", f"{metrics['low_risk']:,}", "Standard handling unless an investigator escalates"),
        ]
    )
    metric_row(
        [
            ("Awaiting review", f"{metrics['awaiting_review']:,}", "Open investigation cases"),
            ("In review", f"{metrics['in_review_cases']:,}", "Cases currently assigned to investigation"),
            ("Closed cases", f"{metrics['closed_cases']:,}", "Closed investigation cases. Closure is not a fraud finding."),
            (
                "Dataset-labeled fraud",
                f"{metrics['dataset_labeled_fraud_count']:,}" if metrics["dataset_labeled_fraud_count"] is not None else "Unavailable",
                "fraud_reported=Y in the loaded file, not an SIU outcome",
            ),
        ]
    )

    st.subheader("Financial intelligence")
    metric_row(
        [
            ("Total claimed", money(metrics["total_claimed_amount"]), "Sum of total_claim_amount in the loaded file"),
            ("High-risk claimed", money(metrics["high_risk_claimed_amount"]), "Claimed amount for HIGH operational risk"),
        ]
    )
    metric_row(
        [
            ("Review-queue claimed", money(metrics["review_queue_claimed_amount"]), "Claimed amount for HIGH and MEDIUM risk claims"),
            (
                "Dataset-labeled claimed",
                money(metrics["dataset_labeled_fraud_amount"]),
                "Claimed amount on rows labeled fraud_reported=Y",
            ),
        ]
    )
    unavailable(
        "Confirmed financial outcomes unavailable",
        "The case store records investigation status, notes, and assignment. It does not record confirmed fraud, recoveries, or amounts prevented. Those figures are omitted rather than estimated.",
    )

    if comparison:
        delta_high = comparison["second_half"]["high_risk"] - comparison["first_half"]["high_risk"]
        st.caption(
            f"Incident-date split at {comparison['split_date']}: "
            f"first half {comparison['first_half']['claims']} claims / {comparison['first_half']['high_risk']} high risk; "
            f"second half {comparison['second_half']['claims']} claims / {comparison['second_half']['high_risk']} high risk "
            f"({delta_high:+d} high-risk). {comparison['note']}"
        )

    st.plotly_chart(risk_distribution(claims), use_container_width=True)
    explain_chart(chart_meaning("risk_distribution", metrics))
    trend = trend_chart(claims)
    if trend is None:
        unavailable("Trend unavailable", "The loaded file has no usable incident_date values.")
    else:
        st.plotly_chart(trend, use_container_width=True)
        explain_chart(chart_meaning("trend", {"comparison": comparison, "note": None if comparison is None else comparison["note"]}))

    amounts = amount_chart(claims)
    if amounts is None:
        unavailable("Claimed amounts unavailable", "total_claim_amount is not present in the loaded file.")
    else:
        st.plotly_chart(amounts, use_container_width=True)
        explain_chart(chart_meaning("amounts", metrics))
    indicator_counts = rule_indicator_counts(workspace["assessments"])
    indicators = indicator_chart(indicator_counts)
    if indicators is None:
        unavailable("No rule indicators", "No configurable red-flag rules fired on this book.")
    else:
        st.plotly_chart(indicators, use_container_width=True)
        top = None if indicator_counts.empty else indicator_counts.iloc[0]
        explain_chart(
            chart_meaning(
                "indicators",
                {"top_indicator": None if top is None else top["indicator"], "top_count": None if top is None else int(top["claims"])},
            )
        )

    st.subheader("Priority review queue")
    queue = claims[claims["risk_category"].isin(["HIGH", "MEDIUM"])].sort_values(
        "operational_risk_score", ascending=False
    )
    st.dataframe(
        queue[
            [
                column
                for column in [
                    "claim_id",
                    "risk_category",
                    "operational_risk_score",
                    "fraud_probability",
                    "incident_date",
                    "incident_state",
                    "total_claim_amount",
                    "incident_severity",
                ]
                if column in queue.columns
            ]
        ].head(15),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Recent investigator activity")
    events = store().list_audit(limit=8)
    if not events:
        st.info("No audit events recorded yet.")
    else:
        st.dataframe(events, use_container_width=True, hide_index=True)
