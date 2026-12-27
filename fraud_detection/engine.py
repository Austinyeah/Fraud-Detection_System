"""Hybrid fraud assessment combining models, rules, graphs, and documents."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from fraud_detection.config import (
    DEFAULT_MODEL_NAME,
    DEFAULT_RANDOM_STATE,
    DEFAULT_TEST_SIZE,
    NUMERIC_COLUMNS,
)
from fraud_detection.documents import DocumentIntelligence
from fraud_detection.evaluate import compute_metrics
from fraud_detection.explain import build_explanation, top_model_factors
from fraud_detection.graph import ClaimGraphAnalyzer
from fraud_detection.models import build_estimator
from fraud_detection.preprocess import build_preprocessor, prepare_prediction_table, prepare_training_table
from fraud_detection.rules import RulesEngine, load_rule_config
from fraud_detection.schema import require_valid_claims_frame


def _claim_id(row: pd.Series, index: Any) -> str:
    if "policy_number" in row and pd.notna(row["policy_number"]):
        return str(row["policy_number"])
    return f"row-{index}"


def _risk_category(score: float, high: float, medium: float) -> str:
    if score >= high:
        return "HIGH"
    if score >= medium:
        return "MEDIUM"
    return "LOW"


class HybridFraudEngine:
    """Assess claims with complementary detectors and an auditable explanation."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        rules_path: str | Path | None = None,
    ) -> None:
        self.model_name = model_name
        self.rules = RulesEngine(path=rules_path)
        self.scoring = self.rules.config.get("scoring", {})
        self.pipeline: Pipeline | None = None
        self.anomaly = IsolationForest(
            n_estimators=200,
            contamination=0.15,
            random_state=DEFAULT_RANDOM_STATE,
        )
        self.graph = ClaimGraphAnalyzer()
        self.documents = DocumentIntelligence()
        self.history = pd.DataFrame()
        self.metrics: dict[str, Any] | None = None
        self.anomaly_reference: np.ndarray | None = None
        self.review_thresholds = {"high": 0.70, "medium": 0.45}

    def fit(
        self,
        frame: pd.DataFrame,
        *,
        test_size: float = DEFAULT_TEST_SIZE,
        random_state: int = DEFAULT_RANDOM_STATE,
    ) -> "HybridFraudEngine":
        require_valid_claims_frame(frame, require_target=True)
        features, target = prepare_training_table(frame)
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=test_size,
            random_state=random_state,
            stratify=target,
        )
        holdout_pipeline = self._build_pipeline()
        holdout_pipeline.fit(x_train, y_train)
        holdout_pred = holdout_pipeline.predict(x_test)
        holdout_proba = holdout_pipeline.predict_proba(x_test)[:, 1]
        holdout_metrics = compute_metrics(y_test.to_numpy(), holdout_pred, holdout_proba)

        pipeline = self._build_pipeline()
        pipeline.fit(features, target)
        numeric = features.loc[:, list(NUMERIC_COLUMNS)].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        self.anomaly.fit(numeric)
        self.anomaly_reference = -self.anomaly.score_samples(numeric)
        self.graph.fit(frame)
        self.history = frame.copy()
        self.pipeline = pipeline
        training_scores = [
            item["operational_risk_score"] for item in self.assess(frame)
        ]
        self.review_thresholds = self._resolve_thresholds(training_scores)
        self.metrics = {
            "model_name": self.model_name,
            "n_train": int(len(x_train)),
            "n_test": int(len(x_test)),
            "test": holdout_metrics,
            "note": (
                "Hold-out metrics describe the calibrated supervised model only. "
                "The operational risk score also uses rules, anomaly, graph, and document indicators."
            ),
            "review_thresholds": self.review_thresholds,
        }
        return self

    def _resolve_thresholds(self, scores: list[float]) -> dict[str, float]:
        if self.scoring.get("use_absolute_thresholds"):
            return {
                "high": float(self.scoring.get("high_risk_threshold", 0.70)),
                "medium": float(self.scoring.get("medium_risk_threshold", 0.45)),
            }
        values = np.asarray(scores, dtype=float)
        high_p = float(self.scoring.get("high_risk_percentile", 0.95))
        medium_p = float(self.scoring.get("medium_risk_percentile", 0.80))
        return {
            "high": float(np.quantile(values, high_p)),
            "medium": float(np.quantile(values, medium_p)),
        }

    def _build_pipeline(self) -> Pipeline:
        calibrated = CalibratedClassifierCV(build_estimator(self.model_name), method="sigmoid", cv=3)
        return Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", calibrated),
            ]
        )

    def assess(
        self,
        frame: pd.DataFrame,
        documents: dict[str, list[str]] | None = None,
    ) -> list[dict[str, Any]]:
        if self.pipeline is None:
            raise RuntimeError("Hybrid engine is not fitted.")
        require_valid_claims_frame(frame, require_target=False)
        features = prepare_prediction_table(frame)
        probabilities = self.pipeline.predict_proba(features)[:, 1]
        numeric = features.loc[:, list(NUMERIC_COLUMNS)].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        raw_anomaly = -self.anomaly.score_samples(numeric)
        anomaly_scores = _percentile_against_reference(raw_anomaly, self.anomaly_reference)
        graph_results = self.graph.assess_frame(frame)
        weights = self.scoring.get("weights", {})
        high = float(self.review_thresholds["high"])
        medium = float(self.review_thresholds["medium"])

        assessments: list[dict[str, Any]] = []
        for position, ((index, row), probability, anomaly, graph_result) in enumerate(
            zip(frame.iterrows(), probabilities, anomaly_scores, graph_results, strict=False)
        ):
            claim_id = _claim_id(row, index)
            hits = self.rules.evaluate_row(row)
            rules_score = self.rules.score_hits(hits)
            document_payload = None
            document_score = 0.0
            if documents and claim_id in documents:
                findings = []
                scores = []
                for file_path in documents[claim_id]:
                    result = self.documents.assess_file(file_path, claim_id=claim_id)
                    scores.append(result.document_score)
                    findings.extend(
                        {
                            "indicator": item.indicator,
                            "detail": item.detail,
                            "severity": item.severity,
                        }
                        for item in result.findings
                    )
                document_score = float(max(scores) if scores else 0.0)
                document_payload = {"document_score": document_score, "findings": findings}

            operational = (
                float(weights.get("fraud_probability", 0.40)) * float(probability)
                + float(weights.get("rules", 0.25)) * rules_score
                + float(weights.get("anomaly", 0.15)) * float(anomaly)
                + float(weights.get("graph", 0.15)) * float(graph_result["graph_score"])
                + float(weights.get("documents", 0.05)) * document_score
            )
            operational = float(min(1.0, operational))
            category = _risk_category(operational, high, medium)
            model_factors = top_model_factors(self.pipeline, features.iloc[[position]])
            explanation = build_explanation(
                claim_id=claim_id,
                risk_category=category,
                operational_risk=operational,
                fraud_probability=float(probability),
                rule_hits=hits,
                graph_result=graph_result,
                anomaly_score=float(anomaly),
                document_result=document_payload,
                model_factors=model_factors,
            )
            assessments.append(
                {
                    "claim_id": claim_id,
                    "fraud_probability": float(probability),
                    "operational_risk_score": operational,
                    "risk_category": category,
                    "component_scores": {
                        "rules": rules_score,
                        "anomaly": float(anomaly),
                        "graph": float(graph_result["graph_score"]),
                        "documents": document_score,
                    },
                    "graph": graph_result,
                    "explanation": explanation,
                }
            )
        return assessments

    def save(self, output_dir: str | Path) -> Path:
        if self.pipeline is None:
            raise RuntimeError("Nothing to save.")
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model_name": self.model_name,
                "pipeline": self.pipeline,
                "anomaly": self.anomaly,
                "history": self.history,
                "metrics": self.metrics,
                "anomaly_reference": self.anomaly_reference,
                "review_thresholds": self.review_thresholds,
            },
            path / "hybrid_engine.joblib",
        )
        (path / "hybrid_metrics.json").write_text(json.dumps(self.metrics, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, model_path: str | Path) -> "HybridFraudEngine":
        payload = joblib.load(model_path)
        engine = cls(model_name=payload["model_name"])
        engine.pipeline = payload["pipeline"]
        engine.anomaly = payload["anomaly"]
        engine.history = payload.get("history", pd.DataFrame())
        engine.metrics = payload.get("metrics")
        engine.anomaly_reference = payload.get("anomaly_reference")
        engine.review_thresholds = payload.get("review_thresholds", engine.review_thresholds)
        if not engine.history.empty:
            engine.graph.fit(engine.history)
        return engine


def _percentile_against_reference(values: np.ndarray, reference: np.ndarray | None) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return values
    if reference is None or len(reference) == 0:
        return np.zeros_like(values)
    reference = np.asarray(reference, dtype=float)
    return np.asarray([float(np.mean(reference <= value)) for value in values], dtype=float)


def load_scoring_config() -> dict[str, Any]:
    return load_rule_config().get("scoring", {})
