"""Human-readable explanations for hybrid claim assessments."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

DISCLAIMER = (
    "This assessment is an investigation aid. A high risk score is not proof of fraud "
    "and must not be used on its own to deny a claim."
)


def top_model_factors(pipeline: Any, feature_row: pd.DataFrame, limit: int = 5) -> list[dict[str, Any]]:
    """Return the strongest transformed-feature contributions when available."""

    model = pipeline.named_steps["model"]
    if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
        inner = model.calibrated_classifiers_[0]
        model = getattr(inner, "estimator", model)
    preprocessor = pipeline.named_steps["preprocessor"]
    transformed = preprocessor.transform(feature_row)
    names = list(preprocessor.get_feature_names_out())
    values = np.asarray(transformed)[0]

    importances = None
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_)
    elif hasattr(model, "coef_"):
        importances = np.abs(np.asarray(model.coef_)[0])

    factors: list[dict[str, Any]] = []
    if importances is None or len(importances) != len(names):
        ranked = sorted(zip(names, values, strict=False), key=lambda item: abs(item[1]), reverse=True)[:limit]
        for name, value in ranked:
            factors.append(
                {
                    "factor": name,
                    "detail": f"Transformed value {float(value):.3f}",
                    "method": "model_input",
                }
            )
        return factors

    contributions = importances * np.abs(values)
    order = np.argsort(contributions)[::-1][:limit]
    for index in order:
        factors.append(
            {
                "factor": names[index],
                "detail": (
                    f"Model importance {float(importances[index]):.3f}, "
                    f"transformed value {float(values[index]):.3f}"
                ),
                "method": "model_feature_importance",
            }
        )
    return factors


def build_explanation(
    *,
    claim_id: str,
    risk_category: str,
    operational_risk: float,
    fraud_probability: float | None,
    rule_hits: list[Any],
    graph_result: dict[str, Any],
    anomaly_score: float,
    document_result: dict[str, Any] | None,
    model_factors: list[dict[str, Any]],
) -> dict[str, Any]:
    reasons: list[dict[str, Any]] = []
    for hit in rule_hits:
        reasons.append(
            {
                "reason": hit.description,
                "method": "rules",
                "evidence": hit.evidence,
                "investigation": hit.investigation,
            }
        )
    if graph_result.get("connected_claims"):
        reasons.append(
            {
                "reason": "Claim shares identifying attributes with other claims.",
                "method": "graph",
                "evidence": {
                    "connected_claims": graph_result["connected_claims"],
                    "shared_attributes": graph_result["shared_attributes"],
                },
                "investigation": "Review linked claims for repeated locations, vehicles, or parties.",
            }
        )
    if anomaly_score >= 0.7:
        reasons.append(
            {
                "reason": "Claim attributes are unusual compared with the training population.",
                "method": "anomaly",
                "evidence": {"anomaly_score": round(anomaly_score, 3)},
                "investigation": "Compare the claim with peer claims of similar severity and vehicle type.",
            }
        )
    if document_result and document_result.get("findings"):
        for finding in document_result["findings"]:
            reasons.append(
                {
                    "reason": finding["detail"],
                    "method": "documents",
                    "evidence": finding,
                    "investigation": "Inspect the original evidence file and request an unedited source if needed.",
                }
            )
    for factor in model_factors[:3]:
        reasons.append(
            {
                "reason": f"Supervised model highlighted {factor['factor']}.",
                "method": factor["method"],
                "evidence": factor["detail"],
                "investigation": "Treat model factors as correlations, then verify them against the claim file.",
            }
        )

    next_steps = []
    for reason in reasons:
        step = reason.get("investigation")
        if step and step not in next_steps:
            next_steps.append(step)
    if not next_steps:
        next_steps.append("No automated indicators fired. Continue standard claims handling.")

    return {
        "claim_id": claim_id,
        "risk_category": risk_category,
        "operational_risk_score": round(operational_risk, 4),
        "fraud_probability": None if fraud_probability is None else round(fraud_probability, 4),
        "reasons": reasons,
        "recommended_investigation_steps": next_steps,
        "disclaimer": DISCLAIMER,
        "human_review_required": risk_category in {"HIGH", "MEDIUM"},
    }
