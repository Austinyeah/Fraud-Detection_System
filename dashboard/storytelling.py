"""Grounded claim stories, three-level explanations, and question answering.

Every sentence is derived from the loaded claim record, the hybrid assessment,
peer claims in the same book, or an explicit statement that information is
missing. The engine does not invent evidence, confirmed fraud, or savings.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

DISCLAIMER = (
    "This assessment is an investigation aid. A high risk score is not proof of fraud "
    "and must not be used on its own to deny a claim."
)

METHOD_SIMPLE = {
    "rules": "a known warning sign in the claim details",
    "graph": "a shared detail with another claim",
    "anomaly": "details that look unusual compared with other claims",
    "documents": "something in the uploaded files that needs a closer look",
    "model_feature_importance": "a pattern the computer model often saw in past labeled claims",
    "model_input": "a value the computer model used when scoring the claim",
}

MISSING_SENTINELS = {"?", "", "NA", "N/A", "null", "None", "nan"}


def _clean(value: Any) -> Any:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    if isinstance(value, pd.Timestamp):
        return str(value.date())
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, AttributeError):
            pass
    text = str(value).strip()
    if text in MISSING_SENTINELS:
        return None
    return value


def _money(value: Any) -> str | None:
    cleaned = _clean(value)
    if cleaned is None:
        return None
    try:
        return f"${float(cleaned):,.0f}"
    except (TypeError, ValueError):
        return None


def _ordinal(value: float) -> str:
    number = int(round(value))
    suffix = "th" if 10 <= number % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


def _plain_risk(category: str) -> str:
    return {
        "HIGH": "This claim needs a closer look.",
        "MEDIUM": "This claim has some warning signs and should be checked.",
        "LOW": "This claim looks more ordinary than the claims sent for extra review.",
    }.get(category, "The system could not place this claim in a review group.")


def _incident_sentence(claim: pd.Series) -> str:
    incident = _clean(claim.get("incident_type")) or "an incident"
    severity = _clean(claim.get("incident_severity"))
    amount = _money(claim.get("total_claim_amount"))
    date = _clean(claim.get("incident_date"))
    parts = [f"Someone submitted a motor insurance claim about {str(incident).lower()}"]
    if severity:
        parts.append(f"described as {str(severity).lower()}")
    sentence = " ".join(parts) + "."
    extras = []
    if date:
        extras.append(f"The incident date recorded on the claim is {date}.")
    if amount:
        extras.append(f"The amount claimed is {amount}.")
    return " ".join([sentence, *extras])


def missing_information(claim: pd.Series, assessment: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    checks = {
        "police_report_available": "whether a police report exists",
        "collision_type": "the collision type",
        "property_damage": "whether property was damaged",
        "authorities_contacted": "which authorities were contacted",
        "incident_location": "the incident location",
        "witnesses": "the number of witnesses",
    }
    for field, label in checks.items():
        if field in claim and _clean(claim.get(field)) is None:
            missing.append(label)
    documents = float(assessment.get("component_scores", {}).get("documents") or 0)
    if documents == 0:
        missing.append("uploaded photographs or documents for this assessment")
    if "fraud_reported" not in claim:
        missing.append("a historical fraud label")
    return missing


def peer_comparison(claim: pd.Series, book: pd.DataFrame) -> dict[str, Any] | None:
    if "total_claim_amount" not in book.columns or _clean(claim.get("total_claim_amount")) is None:
        return None
    peers = book.copy()
    if "incident_type" in peers.columns and _clean(claim.get("incident_type")) is not None:
        peers = peers[peers["incident_type"] == claim.get("incident_type")]
    if "incident_severity" in peers.columns and _clean(claim.get("incident_severity")) is not None:
        narrowed = peers[peers["incident_severity"] == claim.get("incident_severity")]
        if len(narrowed) >= 8:
            peers = narrowed
    amounts = pd.to_numeric(peers["total_claim_amount"], errors="coerce").dropna()
    if amounts.empty:
        return None
    amount = float(claim.get("total_claim_amount"))
    percentile = float((amounts <= amount).mean())
    return {
        "peer_count": int(len(amounts)),
        "peer_median": float(amounts.median()),
        "peer_mean": float(amounts.mean()),
        "claim_amount": amount,
        "percentile": percentile,
        "filters": {
            "incident_type": _clean(claim.get("incident_type")),
            "incident_severity": _clean(claim.get("incident_severity")) if len(peers) >= 8 else None,
        },
    }


def selected_visuals(claim: pd.Series, assessment: dict[str, Any], book: pd.DataFrame) -> list[str]:
    visuals = ["risk_breakdown"]
    if peer_comparison(claim, book):
        visuals.append("amount_vs_peers")
    if _clean(claim.get("policy_bind_date")) and _clean(claim.get("incident_date")):
        visuals.append("claim_timeline")
    graph = assessment.get("graph") or {}
    if graph.get("connected_claims"):
        visuals.append("claim_network")
    if "incident_state" in book.columns and _clean(claim.get("incident_state")):
        visuals.append("state_context")
    return visuals


def _simple_finding(reason: dict[str, Any]) -> str:
    method = reason.get("method", "")
    text = str(reason.get("reason", "The system recorded a finding."))
    if method == "rules":
        return text[0].upper() + text[1:] if text else text
    if method == "graph":
        others = []
        evidence = reason.get("evidence") or {}
        if isinstance(evidence, dict):
            others = [str(item).replace("claim:", "") for item in evidence.get("connected_claims", [])]
        if others:
            shown = ", ".join(others[:4])
            extra = "" if len(others) <= 4 else f" and {len(others) - 4} more"
            return f"This claim shares a recorded detail with other claims, including {shown}{extra}."
        return "This claim shares a recorded detail with another claim."
    if method == "anomaly":
        return "Some of the claim details look unusual when compared with the other claims in this book."
    if method == "documents":
        return text
    if method.startswith("model"):
        return "The computer model highlighted a pattern that often appeared in past claims that were later labeled as fraud in the training file."
    return text


def _innocent(reason: dict[str, Any]) -> str:
    method = reason.get("method", "")
    mapping = {
        "rules": "There can be an ordinary explanation, such as a late report, missing paperwork, or a genuine emergency.",
        "graph": "People can share a postcode, vehicle type, or other detail without being connected in a dishonest way.",
        "anomaly": "A genuine accident can still look unusual if the circumstances are uncommon.",
        "documents": "A file can be missing metadata or look similar to another file for innocent technical reasons.",
        "model_feature_importance": "A model pattern is a correlation. It does not prove what happened.",
        "model_input": "A model input is a correlation. It does not prove what happened.",
    }
    return mapping.get(method, "An investigator still needs to check whether there is an ordinary explanation.")


def build_claim_analysis(
    claim: pd.Series,
    assessment: dict[str, Any],
    book: pd.DataFrame,
    *,
    engine: Any | None = None,
    case: dict[str, Any] | None = None,
    source: str = "unknown",
) -> dict[str, Any]:
    claim_id = str(assessment["claim_id"])
    reasons = list(assessment.get("explanation", {}).get("reasons", []))
    missing = missing_information(claim, assessment)
    peers = peer_comparison(claim, book)
    visuals = selected_visuals(claim, assessment, book)
    unusual = [_simple_finding(reason) for reason in reasons if reason.get("method") in {"rules", "graph", "anomaly", "documents"}]
    model_notes = [_simple_finding(reason) for reason in reasons if str(reason.get("method", "")).startswith("model")]
    normal: list[str] = []
    if not unusual:
        normal.append("No rule, relationship, anomaly, or document warning signs were recorded for this claim.")
    if peers and peers["percentile"] < 0.75:
        normal.append(
            f"The claimed amount is not higher than most similar claims. It sits at about the {_ordinal(peers['percentile'] * 100)} percentile of {peers['peer_count']} comparable claims."
        )
    if not (assessment.get("graph") or {}).get("connected_claims"):
        normal.append("No shared policy, postcode, vehicle, or location links were found for this claim.")

    surprised: list[str] = []
    if peers and peers["percentile"] >= 0.9:
        surprised.append(
            f"The claimed amount of {_money(peers['claim_amount'])} is higher than {peers['percentile'] * 100:.0f}% of {peers['peer_count']} similar claims, whose typical amount is {_money(peers['peer_median'])}."
        )
    if unusual:
        surprised.append(unusual[0])

    next_steps = list(assessment.get("explanation", {}).get("recommended_investigation_steps", []))
    evidence = []
    for reason in reasons:
        evidence.append(
            {
                "method": reason.get("method"),
                "finding": reason.get("reason"),
                "source": reason.get("evidence"),
                "next_step": reason.get("investigation"),
            }
        )

    story = {
        "looking_for": "Whether this motor claim has warning signs that deserve a closer human review.",
        "examined": (
            f"The claim record for {claim_id}, the hybrid checks used by this platform, "
            f"and {len(book)} claims in the loaded book."
        ),
        "found": unusual or ["No unusual warning signs were recorded beyond the ordinary claim details."],
        "surprised": surprised or ["Nothing in the recorded checks stood out as a surprise beyond the ordinary review process."],
        "normal": normal or ["Some parts of the claim look ordinary, but the system still records the review score."],
        "unusual": unusual or ["No unusual rule, relationship, anomaly, or document findings were recorded."],
        "why_care": (
            "These findings do not prove fraud. They tell a person where to look so a genuine claim is not delayed without reason, "
            "and a questionable claim is not paid without checking."
        ),
        "evidence": evidence,
        "innocent": [_innocent(reason) for reason in reasons[:5]] or ["A low number of warning signs can still hide a problem, and a warning sign can still have an ordinary explanation."],
        "next": next_steps,
        "narrative": _narrative(claim, assessment, unusual, peers, missing),
    }

    simple = {
        "what_happened": _incident_sentence(claim),
        "what_we_discovered": unusual or ["We did not find a recorded warning sign that needs special attention."],
        "why_it_matters": story["why_care"],
        "does_this_prove_fraud": "No. There may be an innocent explanation. A person needs to check the claim.",
        "what_next": next_steps,
        "plain_risk": _plain_risk(assessment["risk_category"]),
    }
    investigator = {
        "claim_id": claim_id,
        "risk_category": assessment["risk_category"],
        "operational_risk_score": assessment["operational_risk_score"],
        "fraud_probability": assessment["fraud_probability"],
        "component_scores": assessment["component_scores"],
        "findings": reasons,
        "peer_comparison": peers,
        "missing_information": missing,
        "case": None if case is None else {key: case.get(key) for key in ("case_id", "status", "assignee", "priority")},
        "recommended_steps": next_steps,
        "innocent_explanations": story["innocent"],
    }
    technical = {
        "claim_id": claim_id,
        "model_name": getattr(engine, "model_name", None),
        "review_thresholds": getattr(engine, "review_thresholds", None),
        "scoring_weights": getattr(engine, "scoring", {}).get("weights") if engine is not None else None,
        "fraud_probability": assessment["fraud_probability"],
        "operational_risk_score": assessment["operational_risk_score"],
        "component_scores": assessment["component_scores"],
        "graph": assessment.get("graph"),
        "model_factors": [reason for reason in reasons if str(reason.get("method", "")).startswith("model")],
        "shap": "SHAP and LIME are not installed. Technical review uses rule evidence, graph links, anomaly rank, document indicators, and model feature contributions.",
        "holdout_metrics": getattr(engine, "metrics", None),
        "source": source,
        "disclaimer": DISCLAIMER,
    }
    return {
        "claim_id": claim_id,
        "facts": {
            "incident_type": _clean(claim.get("incident_type")),
            "incident_severity": _clean(claim.get("incident_severity")),
            "incident_date": _clean(claim.get("incident_date")),
            "policy_bind_date": _clean(claim.get("policy_bind_date")),
            "incident_state": _clean(claim.get("incident_state")),
            "total_claim_amount": None if _clean(claim.get("total_claim_amount")) is None else float(claim.get("total_claim_amount")),
            "dataset_label": _clean(claim.get("fraud_reported")),
        },
        "missing_information": missing,
        "peer_comparison": peers,
        "visuals": visuals,
        "story": story,
        "levels": {"simple": simple, "investigator": investigator, "technical": technical},
        "disclaimer": DISCLAIMER,
        "source": source,
    }


def _narrative(
    claim: pd.Series,
    assessment: dict[str, Any],
    unusual: list[str],
    peers: dict[str, Any] | None,
    missing: list[str],
) -> str:
    amount = _money(claim.get("total_claim_amount")) or "an unrecorded amount"
    incident = _clean(claim.get("incident_type")) or "a motor incident"
    sentences = [
        f"A customer submitted a claim for {amount} after {str(incident).lower()}.",
        "The system examined the claim details, the recorded amounts, and the other claims in this book.",
    ]
    findings = list(unusual)
    if peers and peers["percentile"] >= 0.9:
        findings.append(
            f"The amount claimed is higher than most comparable claims, whose typical amount is {_money(peers['peer_median'])}."
        )
    if findings:
        sentences.append("During the examination, it identified these unusual things:")
        sentences.extend(f"{index}. {item}" for index, item in enumerate(findings, start=1))
    else:
        sentences.append("During the examination, it did not record a strong warning sign.")
    sentences.append("These findings do not prove fraud. Together they only show whether the claim deserves a closer review.")
    if missing:
        sentences.append("Some information is missing: " + ", ".join(missing) + ".")
    next_steps = assessment.get("explanation", {}).get("recommended_investigation_steps") or ["Continue ordinary claims handling."]
    sentences.append("The recommended next step is: " + next_steps[0])
    sentences.append(_plain_risk(assessment["risk_category"]))
    return " ".join(sentences)


def chart_meaning(kind: str, payload: dict[str, Any]) -> dict[str, str]:
    if kind == "risk_distribution":
        high = payload.get("high_risk", 0)
        medium = payload.get("medium_risk", 0)
        low = payload.get("low_risk", 0)
        total = payload.get("claims_assessed", high + medium + low)
        return {
            "shows": "How many claims in this book were placed in the high, medium, and low review groups.",
            "why": "People need to see how much of the book needs extra attention.",
            "notice": f"{high} claims are high risk, {medium} are medium risk, and {low} are low risk, out of {total} assessed claims.",
            "means": "High and medium risk mean a person should review the claim. They do not mean the claim is confirmed fraud.",
            "limits": "The groups come from this book's scores. They are not a national fraud rate.",
        }
    if kind == "trend":
        comparison = payload.get("comparison")
        notice = "The chart shows how many claims happened on each incident date in the loaded book."
        if comparison:
            delta = comparison["second_half"]["high_risk"] - comparison["first_half"]["high_risk"]
            direction = "rose" if delta > 0 else "fell" if delta < 0 else "stayed the same"
            notice = (
                f"High-risk claims {direction} from {comparison['first_half']['high_risk']} in the first half of the dates "
                f"to {comparison['second_half']['high_risk']} in the second half."
            )
        return {
            "shows": "How many assessed claims fall on each incident date, split by review group.",
            "why": "A sudden change can tell a team where to look more closely.",
            "notice": notice,
            "means": "A rise or fall is a pattern in this file. It is not proof that fraud increased or decreased.",
            "limits": payload.get("note") or "The comparison uses the dates in the loaded book only.",
        }
    if kind == "amounts":
        return {
            "shows": "How claimed amounts are spread out in each review group.",
            "why": "Unusually large or small amounts can be worth checking against the damage described.",
            "notice": "Look at whether high-risk claims sit higher or lower than low-risk claims.",
            "means": "A higher amount is not automatically suspicious. Damage type and severity can explain the difference.",
            "limits": "The chart uses total_claim_amount from the loaded file only.",
        }
    if kind == "indicators":
        top = payload.get("top_indicator")
        count = payload.get("top_count")
        notice = "No rule warning signs were counted." if not top else f"The most common warning sign is '{top}', recorded on {count} claims."
        return {
            "shows": "Which rule warning signs appeared most often in this book.",
            "why": "Repeated warning signs show where investigators may spend the most time.",
            "notice": notice,
            "means": "A common warning sign is a prompt to check, not a finding of fraud.",
            "limits": "Only enabled rules in config/rules.yaml are counted.",
        }
    if kind == "states":
        return {
            "shows": "How many high-risk claims were recorded in each incident state.",
            "why": "A concentration in one state can help a team plan reviews.",
            "notice": "Darker states have more high-risk claims in this book.",
            "means": "A darker state does not mean that state is more dishonest. It means this file has more high-risk claims there.",
            "limits": "Street-level locations are not mapped. Only incident_state is used.",
        }
    if kind == "network":
        links = payload.get("links", 0)
        return {
            "shows": "Claims that share a recorded detail such as vehicle identity or postcode.",
            "why": "Shared details can be a lead for a person to compare the claims.",
            "notice": f"The loaded book contains {links} shared-attribute links.",
            "means": "A line between claims is a connection in the data, not proof of a fraud ring.",
            "limits": "Only identifiers present in the claim file are used. Phone numbers, bank accounts, and repairers are not in the sample data.",
        }
    if kind == "metrics":
        metrics = payload.get("metrics") or {}
        precision = metrics.get("precision")
        recall = metrics.get("recall")
        return {
            "shows": "How the supervised model performed on a held-out slice of this sample file.",
            "why": "Teams need to know how often the model is right, and how often it misses labeled fraud.",
            "notice": f"On this split, precision is {precision} and recall is {recall}.",
            "means": "Precision asks: when the model says fraud, how often is the file label fraud? Recall asks: of the file-labeled fraud claims, how many did the model catch? A false positive is a claim flagged when the file label is not fraud.",
            "limits": "These figures describe this sample split only. They are not a production performance claim.",
        }
    if kind == "risk_breakdown":
        scores = payload.get("component_scores") or {}
        strongest = max(scores, key=scores.get) if scores else None
        return {
            "shows": "How much each check contributed to the review score.",
            "why": "Investigators need to see which check drove the alert.",
            "notice": f"The strongest recorded check is {strongest}." if strongest else "No component scores were available.",
            "means": "A high bar means that check added more to the review score. It does not prove fraud.",
            "limits": "The bars are detector scores from 0 to 1. They are not percentages of confirmed fraud.",
        }
    if kind == "amount_vs_peers":
        peers = payload.get("peer_comparison") or {}
        return {
            "shows": "This claim's amount compared with similar claims in the loaded book.",
            "why": "A much larger amount may need a repair estimate review.",
            "notice": (
                f"This claim asks for {_money(peers.get('claim_amount'))}. "
                f"The typical similar claim asks for {_money(peers.get('peer_median'))}."
            ),
            "means": "A higher amount may be justified by the type or extent of damage. The estimate should still be reviewed if the gap is large.",
            "limits": f"Similar claims are other rows in this book, {peers.get('peer_count', 0)} of them after the available filters.",
        }
    if kind == "claim_timeline":
        facts = payload.get("facts") or {}
        return {
            "shows": "When the policy was recorded as starting and when the incident was recorded.",
            "why": "A claim soon after a policy starts can be worth checking.",
            "notice": f"Policy bind date: {facts.get('policy_bind_date')}. Incident date: {facts.get('incident_date')}.",
            "means": "A short gap does not prove fraud. It is a reason to check inception and whether the loss predates the policy.",
            "limits": "The chart uses the dates recorded on the claim. It does not include upload times, because those are not in the sample file.",
        }
    if kind == "claim_network":
        connected = payload.get("connected_claims") or []
        return {
            "shows": "Other claims that share a recorded detail with this claim.",
            "why": "Linked claims can be compared for repeated vehicles, places, or parties.",
            "notice": (
                "This claim is linked to 1 other claim."
                if len(connected) == 1
                else f"This claim is linked to {len(connected)} other claims."
            ),
            "means": "A link is a shared data field, not proof that the claims are part of a scheme.",
            "limits": "Only policy, postcode, vehicle identity, and location fields are used.",
        }
    if kind == "state_context":
        return {
            "shows": "How this claim's incident state compares with other states in the loaded book.",
            "why": "It places the claim in the book's geography.",
            "notice": f"This claim's incident state is {payload.get('incident_state')}.",
            "means": "The state is context. It is not evidence that the claim is fraudulent.",
            "limits": "Only incident_state is available for mapping.",
        }
    return {
        "shows": "A chart generated from the current analysis.",
        "why": "The chart was selected because the underlying fields are present.",
        "notice": "Read the labels and compare the values.",
        "means": "The chart describes the loaded data. It does not confirm fraud.",
        "limits": "If a field is missing, the chart is omitted rather than invented.",
    }


def portfolio_story(metrics: dict[str, Any], comparison: dict[str, Any] | None, source: str) -> str:
    sentences = [
        f"This review looked at {metrics['claims_assessed']} claims from the loaded book.",
        f"{metrics['high_risk']} claims need a closer look, {metrics['medium_risk']} have some warning signs, and {metrics['low_risk']} look more ordinary.",
        f"{metrics['awaiting_review']} investigation cases are still open.",
    ]
    if metrics.get("total_claimed_amount") is not None:
        sentences.append(f"The total amount claimed in this book is {_money(metrics['total_claimed_amount'])}.")
    if comparison:
        delta = comparison["second_half"]["high_risk"] - comparison["first_half"]["high_risk"]
        direction = "more" if delta > 0 else "fewer" if delta < 0 else "the same number of"
        sentences.append(
            f"In the second half of the incident dates there were {direction} high-risk claims than in the first half."
        )
    sentences.append("These figures describe this loaded book. They do not confirm fraud, recoveries, or money saved.")
    if source == "sample":
        sentences.append("The sample file is demonstration data.")
    return " ".join(sentences)


def answer_question(question: str, analysis: dict[str, Any], assessment: dict[str, Any], engine: Any | None = None) -> str:
    text = question.strip().lower()
    if not text:
        return "Ask a question about this claim, the charts, or the next investigation step."
    simple = analysis["levels"]["simple"]
    story = analysis["story"]
    if any(token in text for token in ("simple", "plain", "anyone", "child", "everyday")):
        return " ".join(
            [
                simple["what_happened"],
                simple["plain_risk"],
                "What we discovered: " + " ".join(simple["what_we_discovered"]),
                simple["does_this_prove_fraud"],
                "Next: " + (simple["what_next"][0] if simple["what_next"] else "Continue ordinary handling."),
            ]
        )
    if "why" in text and any(token in text for token in ("flag", "review", "suspicious", "risk")):
        findings = simple["what_we_discovered"]
        return (
            f"{simple['plain_risk']} The recorded reasons are: "
            + " ".join(findings)
            + " "
            + simple["does_this_prove_fraud"]
        )
    if "different" in text or "similar" in text or "compar" in text:
        peers = analysis.get("peer_comparison")
        if not peers:
            return "There are not enough comparable claims in the loaded book to make a fair amount comparison."
        return (
            f"This claim asks for {_money(peers['claim_amount'])}. "
            f"The typical amount among {peers['peer_count']} similar claims is {_money(peers['peer_median'])}. "
            f"This claim sits at about the {_ordinal(peers['percentile'] * 100)} percentile of that group. "
            "A difference can have an ordinary explanation, such as more serious damage."
        )
    if "strongest" in text or "evidence" in text:
        evidence = story["evidence"]
        if not evidence:
            return "No supporting findings were recorded for this claim."
        first = evidence[0]
        return f"The first recorded finding is from {first['method']}: {first['finding']}. Source detail: {first['source']}."
    if "innocent" in text or "ordinary" in text:
        return " ".join(story["innocent"])
    if "chart" in text:
        meanings = [chart_meaning(kind, {**analysis, **(analysis.get("peer_comparison") or {})}) for kind in analysis["visuals"]]
        return " ".join(item["means"] for item in meanings)
    if "next" in text or "should" in text and "investigat" in text:
        return " ".join(story["next"])
    if "removed" in text or "without" in text or "if this" in text:
        return _counterfactual(text, assessment, engine)
    if "missing" in text:
        missing = analysis["missing_information"]
        return "Missing information: " + (", ".join(missing) if missing else "No tracked fields are missing.")
    if "prove" in text or "fraud" in text and "confirm" in text:
        return simple["does_this_prove_fraud"]
    return (
        "I can only answer from this claim's recorded analysis. "
        + story["narrative"]
        + " Ask about the simple explanation, why the claim was flagged, similar claims, evidence, innocent explanations, charts, or next steps."
    )


def _counterfactual(question: str, assessment: dict[str, Any], engine: Any | None) -> str:
    weights = {"fraud_probability": 0.40, "rules": 0.25, "anomaly": 0.15, "graph": 0.15, "documents": 0.05}
    if engine is not None:
        weights = dict(engine.scoring.get("weights", weights))
    components = {
        "fraud_probability": float(assessment["fraud_probability"]),
        "rules": float(assessment["component_scores"]["rules"]),
        "anomaly": float(assessment["component_scores"]["anomaly"]),
        "graph": float(assessment["component_scores"]["graph"]),
        "documents": float(assessment["component_scores"]["documents"]),
    }
    target = None
    aliases = {
        "rule": "rules",
        "rules": "rules",
        "anomal": "anomaly",
        "graph": "graph",
        "network": "graph",
        "document": "documents",
        "photo": "documents",
        "model": "fraud_probability",
        "probability": "fraud_probability",
    }
    for alias, name in aliases.items():
        if alias in question:
            target = name
            break
    if target is None:
        return "Say which check to remove: rules, anomaly, graph, documents, or model probability. The answer will recompute the review score from the recorded weights."
    reduced = dict(components)
    reduced[target] = 0.0
    original = min(1.0, sum(float(weights.get(key, 0)) * value for key, value in components.items()))
    updated = min(1.0, sum(float(weights.get(key, 0)) * value for key, value in reduced.items()))
    return (
        f"If the {target} check were set to zero and the other recorded scores stayed the same, "
        f"the review score would change from {original:.3f} to {updated:.3f}. "
        "This is a calculation on the recorded scores. It is not a new investigation and it does not prove fraud."
    )


def report_text(analysis: dict[str, Any], level: str = "simple") -> str:
    lines = [
        f"Claim analysis report: {analysis['claim_id']}",
        analysis["disclaimer"],
        "",
        "The story behind this claim",
        analysis["story"]["narrative"],
        "",
    ]
    if level == "simple":
        simple = analysis["levels"]["simple"]
        lines.extend(
            [
                "Simple explanation",
                simple["what_happened"],
                simple["plain_risk"],
                "What we discovered:",
                *[f"- {item}" for item in simple["what_we_discovered"]],
                simple["why_it_matters"],
                simple["does_this_prove_fraud"],
                "What should happen next:",
                *[f"- {item}" for item in simple["what_next"]],
            ]
        )
    elif level == "investigator":
        investigator = analysis["levels"]["investigator"]
        lines.extend(
            [
                "Investigator explanation",
                f"Risk category: {investigator['risk_category']}",
                f"Operational risk score: {investigator['operational_risk_score']}",
                f"Fraud probability: {investigator['fraud_probability']}",
                f"Component scores: {investigator['component_scores']}",
                "Findings:",
            ]
        )
        for finding in investigator["findings"]:
            lines.append(f"- [{finding.get('method')}] {finding.get('reason')} | evidence: {finding.get('evidence')}")
        lines.append("Missing information: " + (", ".join(investigator["missing_information"]) or "None recorded"))
        lines.append("Recommended steps:")
        lines.extend(f"- {step}" for step in investigator["recommended_steps"])
    else:
        technical = analysis["levels"]["technical"]
        lines.extend(
            [
                "Technical explanation",
                f"Model: {technical['model_name']}",
                f"Thresholds: {technical['review_thresholds']}",
                f"Weights: {technical['scoring_weights']}",
                f"Fraud probability: {technical['fraud_probability']}",
                f"Operational risk score: {technical['operational_risk_score']}",
                f"Component scores: {technical['component_scores']}",
                f"Graph: {technical['graph']}",
                technical["shap"],
            ]
        )
    lines.extend(["", "Missing information: " + (", ".join(analysis["missing_information"]) or "None recorded")])
    return "\n".join(lines)
