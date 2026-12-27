import pandas as pd

from dashboard.reports import html_report, pdf_report
from dashboard.storytelling import answer_question, build_claim_analysis, chart_meaning, report_text


def _claim() -> pd.Series:
    return pd.Series(
        {
            "claim_id": "1001",
            "incident_type": "Single Vehicle Collision",
            "incident_severity": "Major Damage",
            "incident_date": "2015-01-06",
            "policy_bind_date": "2014-12-20",
            "incident_state": "NC",
            "total_claim_amount": 70000,
            "police_report_available": "?",
            "collision_type": "Front Collision",
            "property_damage": "YES",
            "authorities_contacted": "Police",
            "incident_location": "1 Main Street",
            "witnesses": 0,
            "fraud_reported": "Y",
        }
    )


def _book() -> pd.DataFrame:
    rows = []
    for index in range(12):
        rows.append(
            {
                "claim_id": str(1001 + index),
                "incident_type": "Single Vehicle Collision",
                "incident_severity": "Major Damage",
                "total_claim_amount": 20000 + index * 1000,
                "incident_state": "NC",
                "risk_category": "LOW",
            }
        )
    rows[0]["total_claim_amount"] = 70000
    rows[0]["risk_category"] = "HIGH"
    return pd.DataFrame(rows)


def _assessment() -> dict:
    return {
        "claim_id": "1001",
        "risk_category": "HIGH",
        "operational_risk_score": 0.55,
        "fraud_probability": 0.69,
        "component_scores": {"rules": 0.4, "anomaly": 0.8, "graph": 0.2, "documents": 0.0},
        "graph": {"connected_claims": ["claim:1002"], "shared_attributes": [{"attribute": "insured_zip:1", "other_claims": ["claim:1002"]}]},
        "explanation": {
            "reasons": [
                {
                    "reason": "Police report is unavailable or missing.",
                    "method": "rules",
                    "evidence": "police_report_available=?",
                    "investigation": "Request the police report or a documented reason it was not filed.",
                },
                {
                    "reason": "Claim shares identifying attributes with other claims.",
                    "method": "graph",
                    "evidence": {"connected_claims": ["claim:1002"], "shared_attributes": []},
                    "investigation": "Review linked claims for repeated locations, vehicles, or parties.",
                },
            ],
            "recommended_investigation_steps": [
                "Request the police report or a documented reason it was not filed.",
                "Review linked claims for repeated locations, vehicles, or parties.",
            ],
            "disclaimer": "Investigation aid only.",
        },
    }


def test_claim_analysis_is_grounded_and_plain() -> None:
    analysis = build_claim_analysis(_claim(), _assessment(), _book(), source="sample")
    narrative = analysis["story"]["narrative"]
    assert "$70,000" in narrative
    assert "does not prove fraud" in narrative.lower() or "do not prove fraud" in narrative.lower()
    assert "police report" in analysis["missing_information"][0]
    assert "amount_vs_peers" in analysis["visuals"]
    assert "claim_timeline" in analysis["visuals"]
    assert "claim_network" in analysis["visuals"]
    assert analysis["levels"]["simple"]["does_this_prove_fraud"].startswith("No.")
    assert "SHAP" in analysis["levels"]["technical"]["shap"]
    assert analysis["story"]["evidence"]
    assert analysis["story"]["evidence"][0]["source"] == "police_report_available=?"


def test_question_answering_uses_recorded_analysis() -> None:
    analysis = build_claim_analysis(_claim(), _assessment(), _book())
    simple = answer_question("Explain this claim to me in simple English.", analysis, _assessment())
    assert "does not" in simple.lower() or "No." in simple
    why = answer_question("Why was this claim flagged?", analysis, _assessment())
    assert "Police report" in why or "closer look" in why
    removed = answer_question("What would happen if the rules indicator were removed?", analysis, _assessment())
    assert "review score would change" in removed
    unknown = answer_question("What is the claimant's favourite colour?", analysis, _assessment())
    assert "recorded analysis" in unknown


def test_chart_explanations_and_report_exports() -> None:
    meaning = chart_meaning("risk_distribution", {"high_risk": 50, "medium_risk": 150, "low_risk": 800, "claims_assessed": 1000})
    assert "50" in meaning["notice"]
    assert "do not mean" in meaning["means"]
    analysis = build_claim_analysis(_claim(), _assessment(), _book())
    text = report_text(analysis, "simple")
    assert "Simple explanation" in text
    html = html_report(analysis, "simple")
    assert "Claim analysis 1001" in html
    pdf = pdf_report(analysis, "simple")
    assert pdf.startswith(b"%PDF")
