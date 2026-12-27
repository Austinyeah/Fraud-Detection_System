import pandas as pd

from dashboard.metrics import join_claims, network_edges, portfolio_metrics, rule_indicator_counts


def test_portfolio_metrics_use_claim_amounts_and_leave_outcomes_unavailable() -> None:
    claims = pd.DataFrame(
        {
            "claim_id": ["1", "2", "3"],
            "risk_category": ["HIGH", "MEDIUM", "LOW"],
            "total_claim_amount": [1000, 500, 200],
            "fraud_reported": ["Y", "N", "N"],
        }
    )
    cases = [{"status": "open"}, {"status": "closed"}]
    metrics = portfolio_metrics(claims, cases)
    assert metrics["claims_assessed"] == 3
    assert metrics["high_risk"] == 1
    assert metrics["review_queue_claimed_amount"] == 1500
    assert metrics["dataset_labeled_fraud_amount"] == 1000
    assert metrics["confirmed_fraud_cases"] is None
    assert metrics["recovered_amount"] is None
    assert metrics["estimated_fraud_prevented"] is None


def test_join_and_indicator_helpers() -> None:
    claims = pd.DataFrame({"policy_number": [11, 12], "total_claim_amount": [10, 20], "fraud_reported": ["N", "Y"]})
    assessments = [
        {
            "claim_id": "11",
            "risk_category": "HIGH",
            "operational_risk_score": 0.8,
            "fraud_probability": 0.7,
            "component_scores": {"rules": 0.2, "anomaly": 0.1, "graph": 0.0, "documents": 0.0},
            "explanation": {"reasons": [{"method": "rules", "reason": "Missing police report"}]},
            "graph": {"shared_attributes": [{"attribute": "insured_zip:1", "other_claims": ["claim:12"]}]},
        },
        {
            "claim_id": "12",
            "risk_category": "LOW",
            "operational_risk_score": 0.2,
            "fraud_probability": 0.1,
            "component_scores": {"rules": 0.0, "anomaly": 0.1, "graph": 0.0, "documents": 0.0},
            "explanation": {"reasons": []},
            "graph": {"shared_attributes": []},
        },
    ]
    joined = join_claims(claims, assessments)
    assert list(joined["risk_category"]) == ["HIGH", "LOW"]
    indicators = rule_indicator_counts(assessments)
    assert indicators.iloc[0]["claims"] == 1
    edges = network_edges(assessments)
    assert edges.iloc[0]["target"] == "12"
