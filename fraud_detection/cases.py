"""SQLite investigation case store with an append-only audit trail."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("data") / "fraud_ops.db"
ALLOWED_STATUSES = {"open", "in_review", "closed"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class CaseStore:
    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _init(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS cases (
                    case_id TEXT PRIMARY KEY,
                    claim_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    assignee TEXT,
                    risk_category TEXT,
                    operational_risk_score REAL,
                    assessment_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS notes (
                    note_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT NOT NULL,
                    author TEXT NOT NULL,
                    body TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_log (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    entity_id TEXT,
                    detail TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )

    def upsert_case(self, assessment: dict[str, Any], actor: str = "system") -> str:
        claim_id = str(assessment["claim_id"])
        case_id = f"CASE-{claim_id}"
        now = _utc_now()
        priority = assessment["risk_category"]
        with self._connect() as connection:
            existing = connection.execute("SELECT case_id FROM cases WHERE case_id = ?", (case_id,)).fetchone()
            payload = json.dumps(assessment)
            if existing:
                connection.execute(
                    """
                    UPDATE cases
                    SET priority = ?, risk_category = ?, operational_risk_score = ?,
                        assessment_json = ?, updated_at = ?
                    WHERE case_id = ?
                    """,
                    (
                        priority,
                        assessment["risk_category"],
                        assessment["operational_risk_score"],
                        payload,
                        now,
                        case_id,
                    ),
                )
                action = "case_updated"
            else:
                connection.execute(
                    """
                    INSERT INTO cases (
                        case_id, claim_id, status, priority, assignee, risk_category,
                        operational_risk_score, assessment_json, created_at, updated_at
                    ) VALUES (?, ?, 'open', ?, NULL, ?, ?, ?, ?, ?)
                    """,
                    (
                        case_id,
                        claim_id,
                        priority,
                        assessment["risk_category"],
                        assessment["operational_risk_score"],
                        payload,
                        now,
                        now,
                    ),
                )
                action = "case_created"
        self.audit(actor, action, case_id, assessment["risk_category"])
        return case_id

    def list_cases(self, status: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM cases"
        params: tuple[Any, ...] = ()
        if status:
            query += " WHERE status = ?"
            params = (status,)
        query += " ORDER BY operational_risk_score DESC"
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def get_case(self, case_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
            if row is None:
                return None
            notes = connection.execute(
                "SELECT author, body, created_at FROM notes WHERE case_id = ? ORDER BY note_id",
                (case_id,),
            ).fetchall()
        payload = dict(row)
        payload["assessment"] = json.loads(payload.pop("assessment_json"))
        payload["notes"] = [dict(note) for note in notes]
        return payload

    def add_note(self, case_id: str, author: str, body: str) -> None:
        if not body.strip():
            raise ValueError("Note body cannot be empty.")
        with self._connect() as connection:
            exists = connection.execute("SELECT 1 FROM cases WHERE case_id = ?", (case_id,)).fetchone()
            if exists is None:
                raise KeyError(f"Unknown case {case_id}")
            connection.execute(
                "INSERT INTO notes (case_id, author, body, created_at) VALUES (?, ?, ?, ?)",
                (case_id, author, body.strip(), _utc_now()),
            )
            connection.execute("UPDATE cases SET updated_at = ? WHERE case_id = ?", (_utc_now(), case_id))
        self.audit(author, "note_added", case_id, body.strip()[:200])

    def update_case(self, case_id: str, *, status: str | None = None, assignee: str | None = None, actor: str = "system") -> None:
        fields = []
        values: list[Any] = []
        if status:
            if status not in ALLOWED_STATUSES:
                raise ValueError(f"Unsupported case status '{status}'.")
            fields.append("status = ?")
            values.append(status)
        if assignee is not None:
            fields.append("assignee = ?")
            values.append(assignee)
        if not fields:
            return
        fields.append("updated_at = ?")
        values.append(_utc_now())
        values.append(case_id)
        with self._connect() as connection:
            connection.execute(f"UPDATE cases SET {', '.join(fields)} WHERE case_id = ?", values)
        self.audit(actor, "case_updated", case_id, json.dumps({"status": status, "assignee": assignee}))

    def audit(self, actor: str, action: str, entity_id: str | None, detail: str | None) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO audit_log (actor, action, entity_id, detail, created_at) VALUES (?, ?, ?, ?, ?)",
                (actor, action, entity_id, detail, _utc_now()),
            )

    def list_audit(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT actor, action, entity_id, detail, created_at FROM audit_log ORDER BY event_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
