"""Portfolio metrics derived from scored claims, labels, and investigation cases.

Confirmed fraud outcomes, recoveries, and savings are not recorded by the
current case store. Those figures are reported as unavailable rather than
estimated.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def claim_id_series(frame: pd.DataFrame) -> pd.Series:
    if "policy_number" in frame.columns:
        return frame["policy_number"].astype(str)
    return pd.Series([f"row-{idx}" for idx in frame.index], index=frame.index)


def assessments_frame(assessments: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for item in assessments:
        rows.append(
            {
                "claim_id": str(item["claim_id"]),
                "risk_category": item["risk_category"],
                "operational_risk_score": float(item["operational_risk_score"]),
                "fraud_probability": float(item["fraud_probability"]),
                "rules_score": float(item["component_scores"]["rules"]),
                "anomaly_score": float(item["component_scores"]["anomaly"]),
                "graph_score": float(item["component_scores"]["graph"]),
                "document_score": float(item["component_scores"]["documents"]),
                "reason_count": len(item.get("explanation", {}).get("reasons", [])),
            }
        )
    return pd.DataFrame(rows)


def join_claims(claims: pd.DataFrame, assessments: list[dict[str, Any]]) -> pd.DataFrame:
    scored = assessments_frame(assessments)
    working = claims.copy()
    working["claim_id"] = claim_id_series(working)
    merged = working.merge(scored, on="claim_id", how="left")
    if "incident_date" in merged.columns:
        merged["incident_date"] = pd.to_datetime(merged["incident_date"], errors="coerce")
    if "total_claim_amount" in merged.columns:
        merged["total_claim_amount"] = pd.to_numeric(merged["total_claim_amount"], errors="coerce")
    return merged


def portfolio_metrics(claims: pd.DataFrame, cases: list[dict[str, Any]]) -> dict[str, Any]:
    assessed = int(claims["risk_category"].notna().sum()) if "risk_category" in claims.columns else 0
    high = int((claims.get("risk_category") == "HIGH").sum()) if assessed else 0
    medium = int((claims.get("risk_category") == "MEDIUM").sum()) if assessed else 0
    low = int((claims.get("risk_category") == "LOW").sum()) if assessed else 0
    open_cases = sum(1 for case in cases if case.get("status") == "open")
    in_review = sum(1 for case in cases if case.get("status") == "in_review")
    closed = sum(1 for case in cases if case.get("status") == "closed")
    amounts = pd.to_numeric(claims.get("total_claim_amount"), errors="coerce") if "total_claim_amount" in claims.columns else pd.Series(dtype=float)
    high_mask = claims["risk_category"] == "HIGH" if "risk_category" in claims.columns else pd.Series(False, index=claims.index)
    review_mask = claims["risk_category"].isin(["HIGH", "MEDIUM"]) if "risk_category" in claims.columns else pd.Series(False, index=claims.index)
    labeled = claims["fraud_reported"].astype(str).str.upper() == "Y" if "fraud_reported" in claims.columns else pd.Series(False, index=claims.index)

    return {
        "claims_assessed": assessed,
        "high_risk": high,
        "medium_risk": medium,
        "low_risk": low,
        "open_cases": open_cases,
        "in_review_cases": in_review,
        "closed_cases": closed,
        "awaiting_review": open_cases,
        "total_claimed_amount": float(amounts.fillna(0).sum()) if len(amounts) else None,
        "high_risk_claimed_amount": float(amounts[high_mask].fillna(0).sum()) if len(amounts) else None,
        "review_queue_claimed_amount": float(amounts[review_mask].fillna(0).sum()) if len(amounts) else None,
        "dataset_labeled_fraud_count": int(labeled.sum()) if "fraud_reported" in claims.columns else None,
        "dataset_labeled_fraud_amount": float(amounts[labeled].fillna(0).sum()) if len(amounts) and "fraud_reported" in claims.columns else None,
        "confirmed_fraud_cases": None,
        "confirmed_fraud_amount": None,
        "recovered_amount": None,
        "estimated_fraud_prevented": None,
    }


def period_comparison(claims: pd.DataFrame) -> dict[str, Any] | None:
    if "incident_date" not in claims.columns or claims["incident_date"].dropna().empty:
        return None
    dated = claims.dropna(subset=["incident_date"]).sort_values("incident_date")
    midpoint = dated["incident_date"].min() + (dated["incident_date"].max() - dated["incident_date"].min()) / 2
    first = dated[dated["incident_date"] <= midpoint]
    second = dated[dated["incident_date"] > midpoint]
    if first.empty or second.empty:
        return None

    def _slice(frame: pd.DataFrame) -> dict[str, Any]:
        amounts = pd.to_numeric(frame.get("total_claim_amount"), errors="coerce")
        return {
            "claims": int(len(frame)),
            "high_risk": int((frame["risk_category"] == "HIGH").sum()) if "risk_category" in frame.columns else 0,
            "claimed_amount": float(amounts.fillna(0).sum()) if amounts is not None else None,
        }

    return {
        "split_date": str(midpoint.date()),
        "first_half": _slice(first),
        "second_half": _slice(second),
        "note": "Comparison splits the loaded book at the midpoint of incident dates. It is not a prior-year baseline.",
    }


def rule_indicator_counts(assessments: list[dict[str, Any]]) -> pd.DataFrame:
    counts: dict[str, int] = {}
    for item in assessments:
        for reason in item.get("explanation", {}).get("reasons", []):
            if reason.get("method") == "rules":
                counts[reason["reason"]] = counts.get(reason["reason"], 0) + 1
    if not counts:
        return pd.DataFrame(columns=["indicator", "claims"])
    frame = pd.DataFrame({"indicator": list(counts), "claims": list(counts.values())})
    return frame.sort_values("claims", ascending=False).reset_index(drop=True)


def network_edges(assessments: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for item in assessments:
        graph = item.get("graph") or {}
        for shared in graph.get("shared_attributes", []):
            for other in shared.get("other_claims", []):
                rows.append(
                    {
                        "source": str(item["claim_id"]),
                        "target": str(other).replace("claim:", ""),
                        "attribute": shared.get("attribute"),
                    }
                )
    return pd.DataFrame(rows)
