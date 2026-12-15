from pathlib import Path
import pytest
from app.audit import AuditRecordIn, AuditStore


def test_append_and_verify_hash_chain(tmp_path: Path):
    db_file = tmp_path / "audit.db"
    store = AuditStore(db_file)

    rec1 = AuditRecordIn(
        case_id="CASE-001",
        record_type="triage",
        triage_tier="TIER_1",
        risk_level="GREEN",
        phi_leak_detected=False,
        rag_confidence=0.95,
        citations=["GUIDELINE-01#S1"],
        escalated=False,
        compliance_decision="APPROVED",
        hitl_decision=None,
        reviewer_name=None,
        reviewer_notes=None,
    )
    r1 = store.append(rec1)
    assert r1["id"] == 1
    assert r1["prev_hash"] == "GENESIS"
    assert len(r1["record_hash"]) == 64

    rec2 = AuditRecordIn(
        case_id="CASE-001",
        record_type="compliance",
        triage_tier="TIER_2",
        risk_level="YELLOW",
        phi_leak_detected=False,
        rag_confidence=0.88,
        citations=["GUIDELINE-02#S2"],
        escalated=True,
        compliance_decision="REQUIRES_REVIEW",
        hitl_decision="OVERRIDE",
        reviewer_name="Dr. Smith",
        reviewer_notes="Approved with accommodation",
    )
    r2 = store.append(rec2)
    assert r2["id"] == 2
    assert r2["prev_hash"] == r1["record_hash"]

    records = store.list_records()
    assert len(records) == 2
    assert records[0]["id"] == 1
    assert records[1]["id"] == 2
    assert records[1]["prev_hash"] == records[0]["record_hash"]

    assert store.verify_chain() is True


def test_tamper_detection_fails_verify_chain(tmp_path: Path):
    db_file = tmp_path / "audit.db"
    store = AuditStore(db_file)

    rec1 = AuditRecordIn(
        case_id="CASE-101",
        record_type="triage",
        triage_tier="TIER_3",
        risk_level="RED",
        phi_leak_detected=True,
        rag_confidence=0.6,
        citations=["RUNBOOK-HIPAA#S4"],
        escalated=True,
        compliance_decision="FLAGGED_PHI",
        hitl_decision=None,
        reviewer_name="Nurse Ratched",
        reviewer_notes="Original un-tampered notes",
    )
    store.append(rec1)

    rec2 = AuditRecordIn(
        case_id="CASE-102",
        record_type="compliance",
        triage_tier="TIER_1",
        risk_level="GREEN",
        phi_leak_detected=False,
        rag_confidence=0.99,
        citations=[],
        escalated=False,
        compliance_decision="APPROVED",
        hitl_decision="CONFIRMED",
        reviewer_name="Dr. Adams",
        reviewer_notes="All clear",
    )
    store.append(rec2)

    assert store.verify_chain() is True

    # Direct SQL UPDATE tampering with reviewer_notes
    import sqlite3
    conn = sqlite3.connect(db_file)
    cur = conn.cursor()
    cur.execute("UPDATE audit_log SET reviewer_notes = 'TAMPERED NOTE' WHERE id = 1")
    conn.commit()
    conn.close()

    assert store.verify_chain() is False


def test_get_case_and_compliance_summary(tmp_path: Path):
    db_file = tmp_path / "audit.db"
    store = AuditStore(db_file)

    rec1 = AuditRecordIn(
        case_id="CASE-201",
        record_type="triage",
        triage_tier="TIER_3",
        risk_level="RED",
        phi_leak_detected=True,
        rag_confidence=0.5,
        citations=["RUNBOOK-HIPAA#S1"],
        escalated=True,
        compliance_decision="FLAGGED_PHI",
        hitl_decision=None,
        reviewer_name=None,
        reviewer_notes=None,
    )
    store.append(rec1)

    rec2 = AuditRecordIn(
        case_id="CASE-201",
        record_type="compliance",
        triage_tier="TIER_3",
        risk_level="RED",
        phi_leak_detected=False,
        rag_confidence=0.7,
        citations=["RUNBOOK-HIPAA#S2"],
        escalated=True,
        compliance_decision="REVIEWED",
        hitl_decision="RE_ESCALATED",
        reviewer_name="Compliance Officer",
        reviewer_notes="Confirmed escalation",
    )
    store.append(rec2)

    rec3 = AuditRecordIn(
        case_id="CASE-202",
        record_type="triage",
        triage_tier="TIER_1",
        risk_level="GREEN",
        phi_leak_detected=False,
        rag_confidence=0.95,
        citations=["GUIDELINE-01#S1"],
        escalated=False,
        compliance_decision="APPROVED",
        hitl_decision=None,
        reviewer_name=None,
        reviewer_notes=None,
    )
    store.append(rec3)

    case_201_records = store.get_case("CASE-201")
    assert len(case_201_records) == 2
    for r in case_201_records:
        assert r["case_id"] == "CASE-201"

    summary = store.compliance_summary()
    assert summary["total_records"] == 3
    assert summary["escalated_records"] == 2
    assert summary["red_risk_records"] == 2
    assert summary["phi_leak_records"] == 1
    assert summary["chain_valid"] is True
