from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class AuditRecordIn(BaseModel):
    case_id: str
    record_type: Literal["triage", "compliance"]
    triage_tier: str | None = None
    risk_level: str | None = None
    phi_leak_detected: bool = False
    rag_confidence: float = 0.0
    citations: list[str] = Field(default_factory=list)
    escalated: bool = False
    compliance_decision: str | None = None
    hitl_decision: str | None = None
    reviewer_name: str | None = None
    reviewer_notes: str | None = None


def compute_canonical_hash(prev_hash: str, payload: dict[str, Any]) -> str:
    """Compute SHA-256 hash using canonical JSON formatting (sorted keys, no whitespace)."""
    canonical_data = {
        "prev_hash": prev_hash,
        "payload": payload,
    }
    canonical_json = json.dumps(canonical_data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


class AuditStore:
    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT NOT NULL,
                    record_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    triage_tier TEXT,
                    risk_level TEXT,
                    phi_leak_detected INTEGER NOT NULL,
                    rag_confidence REAL NOT NULL,
                    citations TEXT NOT NULL,
                    escalated INTEGER NOT NULL,
                    compliance_decision TEXT,
                    hitl_decision TEXT,
                    reviewer_name TEXT,
                    reviewer_notes TEXT,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def _row_to_payload(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        citations = row["citations"]
        if isinstance(citations, str):
            try:
                citations = json.loads(citations)
            except Exception:
                pass

        return {
            "case_id": row["case_id"],
            "record_type": row["record_type"],
            "timestamp": row["timestamp"],
            "triage_tier": row["triage_tier"],
            "risk_level": row["risk_level"],
            "phi_leak_detected": bool(row["phi_leak_detected"]),
            "rag_confidence": float(row["rag_confidence"]),
            "citations": citations,
            "escalated": bool(row["escalated"]),
            "compliance_decision": row["compliance_decision"],
            "hitl_decision": row["hitl_decision"],
            "reviewer_name": row["reviewer_name"],
            "reviewer_notes": row["reviewer_notes"],
        }

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        citations = row["citations"]
        if isinstance(citations, str):
            try:
                citations = json.loads(citations)
            except Exception:
                pass

        return {
            "id": row["id"],
            "case_id": row["case_id"],
            "record_type": row["record_type"],
            "timestamp": row["timestamp"],
            "triage_tier": row["triage_tier"],
            "risk_level": row["risk_level"],
            "phi_leak_detected": bool(row["phi_leak_detected"]),
            "rag_confidence": float(row["rag_confidence"]),
            "citations": citations,
            "escalated": bool(row["escalated"]),
            "compliance_decision": row["compliance_decision"],
            "hitl_decision": row["hitl_decision"],
            "reviewer_name": row["reviewer_name"],
            "reviewer_notes": row["reviewer_notes"],
            "prev_hash": row["prev_hash"],
            "record_hash": row["record_hash"],
        }

    def append(self, record: AuditRecordIn) -> dict[str, Any]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT record_hash FROM audit_log ORDER BY id DESC LIMIT 1")
            last_row = cursor.fetchone()
            prev_hash = last_row["record_hash"] if last_row else "GENESIS"

            timestamp = datetime.now(timezone.utc).isoformat()
            payload = {
                "case_id": record.case_id,
                "record_type": record.record_type,
                "timestamp": timestamp,
                "triage_tier": record.triage_tier,
                "risk_level": record.risk_level,
                "phi_leak_detected": record.phi_leak_detected,
                "rag_confidence": record.rag_confidence,
                "citations": record.citations,
                "escalated": record.escalated,
                "compliance_decision": record.compliance_decision,
                "hitl_decision": record.hitl_decision,
                "reviewer_name": record.reviewer_name,
                "reviewer_notes": record.reviewer_notes,
            }

            record_hash = compute_canonical_hash(prev_hash, payload)

            cursor.execute(
                """
                INSERT INTO audit_log (
                    case_id,
                    record_type,
                    timestamp,
                    triage_tier,
                    risk_level,
                    phi_leak_detected,
                    rag_confidence,
                    citations,
                    escalated,
                    compliance_decision,
                    hitl_decision,
                    reviewer_name,
                    reviewer_notes,
                    prev_hash,
                    record_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.case_id,
                    record.record_type,
                    timestamp,
                    record.triage_tier,
                    record.risk_level,
                    int(record.phi_leak_detected),
                    record.rag_confidence,
                    json.dumps(record.citations),
                    int(record.escalated),
                    record.compliance_decision,
                    record.hitl_decision,
                    record.reviewer_name,
                    record.reviewer_notes,
                    prev_hash,
                    record_hash,
                ),
            )
            inserted_id = cursor.lastrowid
            conn.commit()

            cursor.execute("SELECT * FROM audit_log WHERE id = ?", (inserted_id,))
            row = cursor.fetchone()
            return self._row_to_dict(row)

    def list_records(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM audit_log ORDER BY id ASC LIMIT ?", (limit,))
            rows = cursor.fetchall()
            return [self._row_to_dict(row) for row in rows]

    def get_case(self, case_id: str) -> list[dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM audit_log WHERE case_id = ? ORDER BY id ASC", (case_id,))
            rows = cursor.fetchall()
            return [self._row_to_dict(row) for row in rows]

    def compliance_summary(self) -> dict[str, Any]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) AS total FROM audit_log")
            total = cursor.fetchone()["total"]

            cursor.execute("SELECT COUNT(*) AS count FROM audit_log WHERE escalated = 1")
            escalated = cursor.fetchone()["count"]

            cursor.execute("SELECT COUNT(*) AS count FROM audit_log WHERE UPPER(risk_level) = 'RED'")
            red_risk = cursor.fetchone()["count"]

            cursor.execute("SELECT COUNT(*) AS count FROM audit_log WHERE phi_leak_detected = 1")
            phi_leak = cursor.fetchone()["count"]

        chain_valid = self.verify_chain()

        return {
            "total_records": total,
            "escalated_records": escalated,
            "red_risk_records": red_risk,
            "phi_leak_records": phi_leak,
            "chain_valid": chain_valid,
        }

    def verify_chain(self) -> bool:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM audit_log ORDER BY id ASC")
            rows = cursor.fetchall()

            expected_prev_hash = "GENESIS"
            for row in rows:
                if row["prev_hash"] != expected_prev_hash:
                    return False

                payload = self._row_to_payload(row)
                expected_hash = compute_canonical_hash(row["prev_hash"], payload)
                if row["record_hash"] != expected_hash:
                    return False

                expected_prev_hash = row["record_hash"]

            return True
