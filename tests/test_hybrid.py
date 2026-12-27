from pathlib import Path

import pandas as pd
from PIL import Image

from fraud_detection.api import create_app
from fraud_detection.auth import AuthError, authenticate
from fraud_detection.cases import CaseStore
from fraud_detection.cli import main
from fraud_detection.documents import DocumentIntelligence
from fraud_detection.engine import HybridFraudEngine
from fraud_detection.graph import ClaimGraphAnalyzer
from fraud_detection.rules import RulesEngine


def test_rules_flag_late_night_unwitnessed_claim(claims_frame: pd.DataFrame) -> None:
    row = claims_frame.iloc[0].copy()
    row["incident_hour_of_the_day"] = 2
    row["witnesses"] = 0
    hits = RulesEngine().evaluate_row(row)
    assert any(hit.rule_id == "late_night_no_witness" for hit in hits)


def test_graph_links_repeated_locations(claims_frame: pd.DataFrame) -> None:
    frame = claims_frame.copy()
    frame.loc[0, "incident_location"] = "shared-location"
    frame.loc[1, "incident_location"] = "shared-location"
    analyzer = ClaimGraphAnalyzer().fit(frame.iloc[:0])
    results = analyzer.assess_frame(frame.iloc[:2])
    assert results[0]["graph_score"] > 0
    assert results[0]["connected_claims"]


def test_document_duplicate_hash(tmp_path: Path) -> None:
    image_path = tmp_path / "damage.png"
    Image.new("RGB", (12, 12), color="red").save(image_path)
    detector = DocumentIntelligence()
    first = detector.assess_file(image_path, claim_id="A")
    second = detector.assess_file(image_path, claim_id="B")
    assert first.file_hash == second.file_hash
    assert any(item.indicator == "duplicate_evidence" for item in second.findings)


def test_hybrid_engine_returns_explanations(claims_frame: pd.DataFrame) -> None:
    engine = HybridFraudEngine(model_name="logistic_regression").fit(claims_frame)
    assessments = engine.assess(claims_frame.head(5))
    assert len(assessments) == 5
    first = assessments[0]
    assert first["risk_category"] in {"LOW", "MEDIUM", "HIGH"}
    assert "disclaimer" in first["explanation"]
    assert first["explanation"]["human_review_required"] in {True, False}
    assert 0.0 <= first["fraud_probability"] <= 1.0
    assert 0.0 <= first["operational_risk_score"] <= 1.0
    assert engine.metrics is not None
    assert "pr_auc" in engine.metrics["test"]
    assert engine.review_thresholds["high"] >= engine.review_thresholds["medium"]
    categories = {item["risk_category"] for item in engine.assess(claims_frame)}
    assert categories & {"MEDIUM", "HIGH"}


def test_case_store_notes_and_audit(tmp_path: Path, claims_frame: pd.DataFrame) -> None:
    engine = HybridFraudEngine(model_name="decision_tree").fit(claims_frame)
    assessment = engine.assess(claims_frame.head(1))[0]
    store = CaseStore(tmp_path / "ops.db")
    case_id = store.upsert_case(assessment, actor="tester")
    store.add_note(case_id, "tester", "Requested repair estimate")
    store.update_case(case_id, status="in_review", assignee="siu-1", actor="tester")
    payload = store.get_case(case_id)
    assert payload is not None
    assert payload["status"] == "in_review"
    assert payload["notes"][0]["body"] == "Requested repair estimate"
    assert store.list_audit()


def test_api_requires_key_and_assesses(monkeypatch, tmp_path: Path, claims_frame: pd.DataFrame) -> None:
    monkeypatch.setenv("FRAUD_API_KEYS", "investigator:test-key,admin:admin-key")
    engine = HybridFraudEngine(model_name="decision_tree").fit(claims_frame)
    app = create_app(engine=engine, store=CaseStore(tmp_path / "api.db"))
    client = app.test_client()

    denied = client.post("/v1/claims/assess", json={"claims": claims_frame.head(2).to_dict(orient="records")})
    assert denied.status_code == 401

    response = client.post(
        "/v1/claims/assess",
        json={"claims": claims_frame.head(2).drop(columns=["fraud_reported"]).to_dict(orient="records")},
        headers={"X-API-Key": "test-key"},
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert len(payload["assessments"]) == 2
    health = client.get("/health")
    assert health.get_json()["human_review_required"] is True


def test_authenticate_rejects_unknown_key(monkeypatch) -> None:
    monkeypatch.setenv("FRAUD_API_KEYS", "investigator:test-key")
    try:
        authenticate("wrong-length-key")
        assert False, "expected AuthError"
    except AuthError:
        pass


def test_graph_does_not_double_count_history(claims_frame: pd.DataFrame) -> None:
    frame = claims_frame.head(4).copy()
    frame["incident_location"] = ["A", "A", "B", "C"]
    analyzer = ClaimGraphAnalyzer().fit(frame)
    results = analyzer.assess_frame(frame)
    shared = results[0]["shared_attributes"]
    location_links = [item for item in shared if item["attribute"] == "incident_location:A"]
    assert location_links
    assert location_links[0]["count"] == 1


def test_api_forbids_analyst_from_audit(monkeypatch, tmp_path: Path, claims_frame: pd.DataFrame) -> None:
    monkeypatch.setenv("FRAUD_API_KEYS", "analyst:analyst-key,admin:admin-key")
    engine = HybridFraudEngine(model_name="decision_tree").fit(claims_frame)
    client = create_app(engine=engine, store=CaseStore(tmp_path / "api.db")).test_client()
    response = client.get("/v1/audit", headers={"X-API-Key": "analyst-key"})
    assert response.status_code == 403


def test_cli_assess_writes_artifacts(claims_frame: pd.DataFrame, tmp_path: Path) -> None:
    data_path = tmp_path / "claims.csv"
    claims_frame.to_csv(data_path, index=False)
    output = tmp_path / "assessments.json"
    db_path = tmp_path / "ops.db"
    artifacts = tmp_path / "artifacts"
    assert (
        main(
            [
                "assess",
                "--data",
                str(data_path),
                "--output",
                str(output),
                "--db",
                str(db_path),
                "--output-dir",
                str(artifacts),
                "--model",
                "decision_tree",
            ]
        )
        == 0
    )
    assert output.exists()
    assert (artifacts / "hybrid_engine.joblib").exists()
    assert db_path.exists()
