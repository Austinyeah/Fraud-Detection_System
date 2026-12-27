"""Configurable rules engine for known motor-claim red flags."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from fraud_detection.config import MISSING_SENTINELS

DEFAULT_RULES_PATH = Path(__file__).resolve().parents[1] / "config" / "rules.yaml"


@dataclass(frozen=True)
class RuleHit:
    rule_id: str
    category: str
    weight: float
    description: str
    evidence: str
    investigation: str
    method: str = "rules"


def load_rule_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else DEFAULT_RULES_PATH
    with config_path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if "rules" not in payload:
        raise ValueError(f"Rules file {config_path} does not contain a 'rules' list.")
    return payload


def _clean(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, str) and value.strip() in MISSING_SENTINELS:
        return None
    return value


def _as_float(value: Any) -> float | None:
    value = _clean(value)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_date(value: Any) -> datetime | None:
    value = _clean(value)
    if value is None:
        return None
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.to_pydatetime()


class RulesEngine:
    """Evaluate configurable claim-level red flags."""

    def __init__(self, config: dict[str, Any] | None = None, path: str | Path | None = None) -> None:
        self.config = config or load_rule_config(path)
        self.rules = [rule for rule in self.config.get("rules", []) if rule.get("enabled", True)]

    def evaluate_row(self, row: pd.Series) -> list[RuleHit]:
        hits: list[RuleHit] = []
        for rule in self.rules:
            hit = self._evaluate_rule(rule, row)
            if hit is not None:
                hits.append(hit)
        return hits

    def score_hits(self, hits: list[RuleHit]) -> float:
        return float(min(1.0, sum(hit.weight for hit in hits)))

    def _evaluate_rule(self, rule: dict[str, Any], row: pd.Series) -> RuleHit | None:
        rule_id = rule["id"]
        evaluators = {
            "late_night_no_witness": self._late_night_no_witness,
            "missing_police_report": self._missing_police_report,
            "claim_soon_after_bind": self._claim_soon_after_bind,
            "minor_severity_high_vehicle_claim": self._minor_severity_high_vehicle_claim,
            "injury_mismatch": self._injury_mismatch,
            "claim_amount_inconsistency": self._claim_amount_inconsistency,
            "collision_details_missing": self._collision_details_missing,
            "theft_with_collision_detail": self._theft_with_collision_detail,
        }
        evaluator = evaluators.get(rule_id)
        if evaluator is None:
            return None
        evidence = evaluator(row)
        if not evidence:
            return None
        return RuleHit(
            rule_id=rule_id,
            category=str(rule.get("category", "general")),
            weight=float(rule.get("weight", 0.1)),
            description=str(rule.get("description", rule_id)),
            evidence=evidence,
            investigation=str(rule.get("investigation", "Review the claim file.")),
        )

    def _late_night_no_witness(self, row: pd.Series) -> str | None:
        hour = _as_float(row.get("incident_hour_of_the_day"))
        witnesses = _as_float(row.get("witnesses"))
        if hour is None or witnesses is None:
            return None
        if 0 <= hour <= 4 and witnesses == 0:
            return f"incident_hour_of_the_day={int(hour)}, witnesses=0"
        return None

    def _missing_police_report(self, row: pd.Series) -> str | None:
        value = _clean(row.get("police_report_available"))
        if value is None or str(value).strip().upper() in {"NO", "N"}:
            return f"police_report_available={row.get('police_report_available')}"
        return None

    def _claim_soon_after_bind(self, row: pd.Series) -> str | None:
        bind = _parse_date(row.get("policy_bind_date"))
        incident = _parse_date(row.get("incident_date"))
        if bind is None or incident is None:
            return None
        days = (incident.date() - bind.date()).days
        if 0 <= days <= 30:
            return f"policy_bind_date={bind.date()}, incident_date={incident.date()}, days={days}"
        return None

    def _minor_severity_high_vehicle_claim(self, row: pd.Series) -> str | None:
        severity = str(_clean(row.get("incident_severity")) or "")
        vehicle_claim = _as_float(row.get("vehicle_claim"))
        if vehicle_claim is None:
            return None
        if "minor" in severity.lower() and vehicle_claim >= 15000:
            return f"incident_severity={severity}, vehicle_claim={vehicle_claim:.2f}"
        return None

    def _injury_mismatch(self, row: pd.Series) -> str | None:
        injuries = _as_float(row.get("bodily_injuries"))
        injury_claim = _as_float(row.get("injury_claim"))
        if injuries is None or injury_claim is None:
            return None
        if injuries == 0 and injury_claim > 0:
            return f"bodily_injuries=0, injury_claim={injury_claim:.2f}"
        if injuries > 0 and injury_claim == 0:
            return f"bodily_injuries={int(injuries)}, injury_claim=0"
        return None

    def _claim_amount_inconsistency(self, row: pd.Series) -> str | None:
        total = _as_float(row.get("total_claim_amount"))
        parts = [_as_float(row.get(column)) for column in ("injury_claim", "property_claim", "vehicle_claim")]
        if total is None or any(part is None for part in parts):
            return None
        component_sum = sum(part or 0.0 for part in parts)
        if abs(total - component_sum) > 1.0:
            return f"total_claim_amount={total:.2f}, component_sum={component_sum:.2f}"
        return None

    def _collision_details_missing(self, row: pd.Series) -> str | None:
        incident_type = str(_clean(row.get("incident_type")) or "")
        collision = _clean(row.get("collision_type"))
        if "collision" in incident_type.lower() and collision is None:
            return f"incident_type={incident_type}, collision_type missing"
        return None

    def _theft_with_collision_detail(self, row: pd.Series) -> str | None:
        incident_type = str(_clean(row.get("incident_type")) or "")
        collision = _clean(row.get("collision_type"))
        if "theft" in incident_type.lower() and collision is not None:
            return f"incident_type={incident_type}, collision_type={collision}"
        return None
