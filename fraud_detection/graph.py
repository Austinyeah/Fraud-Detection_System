"""Relationship analytics for repeated claim attributes."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import networkx as nx
import pandas as pd

from fraud_detection.config import MISSING_SENTINELS

GRAPH_KEYS = (
    "incident_location",
    "policy_number",
    "insured_zip",
    "vehicle_identity",
)


def _clean(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)) or pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text in MISSING_SENTINELS:
        return None
    return text


def _claim_id(row: pd.Series, index: Any) -> str:
    policy = _clean(row.get("policy_number"))
    return policy or f"row-{index}"


def enrich_graph_fields(frame: pd.DataFrame) -> pd.DataFrame:
    enriched = frame.copy()
    make = enriched["auto_make"].map(_clean) if "auto_make" in enriched.columns else None
    model = enriched["auto_model"].map(_clean) if "auto_model" in enriched.columns else None
    year = enriched["auto_year"].map(_clean) if "auto_year" in enriched.columns else None
    if make is not None and model is not None and year is not None:
        enriched["vehicle_identity"] = [
            f"{mk}|{md}|{yr}" if mk and md and yr else None
            for mk, md, yr in zip(make, model, year, strict=False)
        ]
    else:
        enriched["vehicle_identity"] = None
    return enriched


class ClaimGraphAnalyzer:
    """Build a claim-attribute graph and score repeated relationships."""

    def __init__(self) -> None:
        self.history = pd.DataFrame()
        self.graph = nx.Graph()

    def fit(self, frame: pd.DataFrame) -> "ClaimGraphAnalyzer":
        self.history = enrich_graph_fields(frame)
        self.graph = self._build_graph(self.history)
        return self

    def assess_frame(self, frame: pd.DataFrame) -> list[dict[str, Any]]:
        scoring = enrich_graph_fields(frame).reset_index(drop=True)
        scoring_ids = [_claim_id(row, index) for index, row in scoring.iterrows()]
        history = self.history.copy()
        if not history.empty:
            history = enrich_graph_fields(history).reset_index(drop=True)
            history_ids = [_claim_id(row, index) for index, row in history.iterrows()]
            history = history.loc[[claim_id not in set(scoring_ids) for claim_id in history_ids]]
        combined = pd.concat([history, scoring], ignore_index=True)
        graph = self._build_graph(combined)
        results: list[dict[str, Any]] = []
        for index, row in scoring.iterrows():
            claim_node = f"claim:{_claim_id(row, index)}"
            results.append(self._score_claim(graph, claim_node, row))
        return results

    def _build_graph(self, frame: pd.DataFrame) -> nx.Graph:
        graph = nx.Graph()
        for index, row in frame.iterrows():
            claim_node = f"claim:{_claim_id(row, index)}"
            graph.add_node(claim_node, kind="claim")
            for key in GRAPH_KEYS:
                value = _clean(row.get(key))
                if value is None:
                    continue
                attribute_node = f"{key}:{value}"
                graph.add_node(attribute_node, kind=key)
                graph.add_edge(claim_node, attribute_node)
        return graph

    def _score_claim(self, graph: nx.Graph, claim_node: str, row: pd.Series) -> dict[str, Any]:
        if claim_node not in graph:
            return {
                "graph_score": 0.0,
                "connected_claims": [],
                "shared_attributes": [],
                "component_size": 1,
            }

        shared: list[dict[str, Any]] = []
        connected: set[str] = set()
        for neighbor in graph.neighbors(claim_node):
            sibling_claims = [
                node for node in graph.neighbors(neighbor) if node != claim_node and node.startswith("claim:")
            ]
            if sibling_claims:
                shared.append(
                    {
                        "attribute": neighbor,
                        "other_claims": sibling_claims,
                        "count": len(sibling_claims),
                    }
                )
                connected.update(sibling_claims)

        component_size = len(nx.node_connected_component(graph, claim_node))
        # Repeated locations or vehicles are more informative than a unique policy number.
        score = 0.0
        for item in shared:
            if item["attribute"].startswith("incident_location:"):
                score += min(0.45, 0.20 * item["count"])
            elif item["attribute"].startswith("vehicle_identity:"):
                score += min(0.35, 0.15 * item["count"])
            elif item["attribute"].startswith("insured_zip:"):
                score += min(0.15, 0.03 * item["count"])
        return {
            "graph_score": float(min(1.0, score)),
            "connected_claims": sorted(connected),
            "shared_attributes": shared,
            "component_size": int(component_size),
        }


def summarize_networks(assessments: list[dict[str, Any]]) -> dict[str, Any]:
    clusters: dict[str, int] = defaultdict(int)
    for item in assessments:
        for shared in item.get("shared_attributes", []):
            clusters[shared["attribute"]] += 1
    ranked = sorted(clusters.items(), key=lambda pair: pair[1], reverse=True)
    return {"repeated_attributes": [{"attribute": key, "claims": value} for key, value in ranked[:20]]}
