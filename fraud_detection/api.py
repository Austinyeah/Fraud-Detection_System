"""Flask API for claim assessment and investigation workflow."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request

from fraud_detection.auth import AuthError, authenticate, require_role
from fraud_detection.cases import CaseStore
from fraud_detection.engine import HybridFraudEngine
from fraud_detection.schema import DataValidationError

ENGINE: HybridFraudEngine | None = None
STORE = CaseStore(os.environ.get("FRAUD_DB_PATH", "data/fraud_ops.db"))


def create_app(engine: HybridFraudEngine | None = None, store: CaseStore | None = None) -> Flask:
    app = Flask(__name__)
    app.config["ENGINE"] = engine
    app.config["STORE"] = store or STORE

    def current_engine() -> HybridFraudEngine:
        loaded = app.config.get("ENGINE")
        if loaded is None:
            model_path = Path(os.environ.get("FRAUD_ENGINE_PATH", "artifacts/hybrid_engine.joblib"))
            if not model_path.exists():
                raise RuntimeError("No fitted hybrid engine is available. Train one first.")
            loaded = HybridFraudEngine.load(model_path)
            app.config["ENGINE"] = loaded
        return loaded

    def principal():
        return authenticate(request.headers.get("X-API-Key"))

    @app.errorhandler(AuthError)
    def handle_auth(error: AuthError):
        message = str(error)
        status = 403 if "not permitted" in message else 401
        return jsonify({"error": message}), status

    @app.errorhandler(ValueError)
    def handle_value_error(error: ValueError):
        return jsonify({"error": str(error)}), 400

    @app.errorhandler(KeyError)
    def handle_key_error(error: KeyError):
        return jsonify({"error": str(error)}), 404

    @app.errorhandler(DataValidationError)
    def handle_validation(error: DataValidationError):
        return jsonify({"error": str(error)}), 400

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "human_review_required": True})

    @app.post("/v1/claims/assess")
    def assess_claims():
        actor = principal()
        require_role(actor, {"investigator", "analyst", "admin"})
        payload = request.get_json(force=True, silent=False) or {}
        claims = payload.get("claims")
        if not isinstance(claims, list) or not claims:
            raise ValueError("Request body must include a non-empty 'claims' list.")
        frame = pd.DataFrame(claims)
        assessments = current_engine().assess(frame, documents=payload.get("documents"))
        store_ = app.config["STORE"]
        case_ids = []
        for assessment in assessments:
            if assessment["risk_category"] in {"HIGH", "MEDIUM"}:
                case_ids.append(store_.upsert_case(assessment, actor=actor.name))
        store_.audit(actor.name, "claims_assessed", None, str(len(assessments)))
        return jsonify({"assessments": assessments, "cases": case_ids})

    @app.get("/v1/cases")
    def list_cases():
        actor = principal()
        require_role(actor, {"investigator", "admin"})
        return jsonify({"cases": app.config["STORE"].list_cases(request.args.get("status"))})

    @app.get("/v1/cases/<case_id>")
    def get_case(case_id: str):
        actor = principal()
        require_role(actor, {"investigator", "admin"})
        payload = app.config["STORE"].get_case(case_id)
        if payload is None:
            return jsonify({"error": "Case not found"}), 404
        return jsonify(payload)

    @app.post("/v1/cases/<case_id>/notes")
    def add_note(case_id: str):
        actor = principal()
        require_role(actor, {"investigator", "admin"})
        body = (request.get_json(force=True) or {}).get("body", "")
        app.config["STORE"].add_note(case_id, actor.name, body)
        return jsonify({"status": "ok"})

    @app.post("/v1/cases/<case_id>/status")
    def update_status(case_id: str):
        actor = principal()
        require_role(actor, {"investigator", "admin"})
        payload = request.get_json(force=True) or {}
        app.config["STORE"].update_case(
            case_id,
            status=payload.get("status"),
            assignee=payload.get("assignee"),
            actor=actor.name,
        )
        return jsonify({"status": "ok"})

    @app.get("/v1/audit")
    def audit():
        actor = principal()
        require_role(actor, {"admin"})
        return jsonify({"events": app.config["STORE"].list_audit()})

    return app


def main() -> None:
    app = create_app()
    app.run(host=os.environ.get("FRAUD_API_HOST", "127.0.0.1"), port=int(os.environ.get("FRAUD_API_PORT", "8080")))


if __name__ == "__main__":
    main()
