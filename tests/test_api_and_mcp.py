from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient

from app.llm import TriageClassification, classify_intake
from app.main import app
from app.mcp_server import (
    get_case_audit,
    get_compliance_summary,
    list_audit_records,
)
from app.rag import CitationChunk, RetrievalResult


def test_health_and_redact_and_rag_endpoints() -> None:
    client = TestClient(app)

    # 1. GET /health
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "ok"
    assert "ollama_model" in health_data

    # 2. POST /redact
    redact_resp = client.post(
        "/redact",
        json={
            "text": "Patient SSN 123-45-6789, DOB 04/12/1988, email jane@example.org for CASE-2026-003."
        },
    )
    assert redact_resp.status_code == 200
    redact_data = redact_resp.json()
    assert redact_data["phi_leak_detected"] is True
    assert "123-45-6789" not in redact_data["redacted_text"]
    assert "CASE-2026-003" in redact_data["redacted_text"]
    assert "SSN" in redact_data["redacted_fields"]
    assert redact_data["redaction_count"] >= 3

    # 3. POST /rag/eligibility
    elig_resp = client.post(
        "/rag/eligibility",
        json={
            "query": "ADA mobility wheelchair transport extended appointment scheduling",
            "top_k": 3,
        },
    )
    assert elig_resp.status_code == 200
    elig_data = elig_resp.json()
    assert len(elig_data["citations"]) >= 1
    assert elig_data["rag_confidence"] > 0.0
    assert elig_data["formatted_context"] != ""

    # 4. POST /rag/runbook
    runbook_resp = client.post(
        "/rag/runbook",
        json={
            "query": "HIPAA PHI leak incident response redaction containment",
            "top_k": 2,
        },
    )
    assert runbook_resp.status_code == 200
    runbook_data = runbook_resp.json()
    assert len(runbook_data["citations"]) >= 1
    assert runbook_data["rag_confidence"] > 0.0
    assert runbook_data["formatted_context"] != ""


def test_classify_fallback_when_ollama_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Point OLLAMA_BASE_URL at an unreachable local port
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5-coder:3b")

    client = TestClient(app)

    # Routine / missing-docs case -> Yellow fallback, never 500
    resp = client.post(
        "/triage/classify",
        json={
            "redacted_notes": "Applicant requests unspecified clinic visit arrangements. No documents provided.",
            "requested_accommodation": "Unspecified clinic visit assistance",
            "documents_attached": [],
            "phi_leak_detected": False,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["triageTier"] in {"Routine", "Expedited", "Missing Docs"}
    assert data["triageTier"] == "Missing Docs"
    assert data["riskLevel"] == "Yellow"
    assert data["fallbackUsed"] is True
    assert isinstance(data["citedSummary"], str) and len(data["citedSummary"]) > 0
    assert isinstance(data["missingDocuments"], list) and len(data["missingDocuments"]) >= 1
    assert isinstance(data["recommendedAction"], str) and len(data["recommendedAction"]) > 0

    # Urgent + PHI case -> Red fallback, never 500
    urgent_resp = client.post(
        "/triage/classify",
        json={
            "redacted_notes": "URGENT CLINICAL ALERT: severe acute chest tightness and shortness of breath. SSN [REDACTED_SSN].",
            "requested_accommodation": "Emergency clinical transport and expedited cardiac evaluation",
            "documents_attached": ["intake_form.pdf"],
            "phi_leak_detected": True,
        },
    )
    assert urgent_resp.status_code == 200
    urgent_data = urgent_resp.json()
    assert urgent_data["triageTier"] == "Expedited"
    assert urgent_data["riskLevel"] == "Red"
    assert urgent_data["urgentClinicalFlag"] is True
    assert urgent_data["fallbackUsed"] is True


def test_classify_fallback_on_malformed_ollama_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_response = MagicMock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {
        "message": {"content": "NOT VALID JSON {{{{"}
    }
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: mock_response)

    rag_result = RetrievalResult(
        citations=[
            CitationChunk(
                section_id="[ADA-101]",
                title="Reasonable Accommodation",
                category="ADA",
                content="Mobility accommodations require provider referral.",
                score=5.2,
            )
        ],
        rag_confidence=0.75,
        formatted_context="### [ADA-101] Reasonable Accommodation",
    )

    result = classify_intake(
        redacted_notes="Applicant has mobility limitations with referral attached.",
        requested_accommodation="Extended scheduling",
        documents_attached=["referral_letter.pdf"],
        rag_result=rag_result,
        phi_leak_detected=False,
    )
    assert isinstance(result, TriageClassification)
    assert result.fallbackUsed is True
    assert result.riskLevel == "Yellow"
    assert "[ADA-101]" in result.citedSummary


def test_classify_valid_ollama_json_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_response = MagicMock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {
        "message": {
            "content": (
                '{"triageTier": "Routine", "riskLevel": "Green", '
                '"urgentClinicalFlag": false, '
                '"citedSummary": "Routine mobility accommodation supported by [ADA-101].", '
                '"missingDocuments": [], '
                '"recommendedAction": "Approve standard scheduling accommodation."}'
            )
        }
    }
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: mock_response)

    rag_result = RetrievalResult(
        citations=[
            CitationChunk(
                section_id="[ADA-101]",
                title="Reasonable Accommodation",
                category="ADA",
                content="Mobility accommodations require provider referral.",
                score=5.2,
            )
        ],
        rag_confidence=0.82,
        formatted_context="### [ADA-101] Reasonable Accommodation",
    )

    result = classify_intake(
        redacted_notes="Provider referral attached confirming mobility limitations.",
        requested_accommodation="Extended scheduling",
        documents_attached=["referral_letter.pdf"],
        rag_result=rag_result,
        phi_leak_detected=False,
    )
    assert result.triageTier == "Routine"
    assert result.riskLevel == "Green"
    assert result.urgentClinicalFlag is False
    assert result.fallbackUsed is False
    assert "[ADA-101]" in result.citedSummary


def test_classify_enforces_post_validation_safety_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _mock_ollama_json(payload_json: str) -> None:
        mock_response = MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {"message": {"content": payload_json}}
        monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: mock_response)

    high_conf_rag = RetrievalResult(
        citations=[
            CitationChunk(
                section_id="[ADA-101]",
                title="Reasonable Accommodation",
                category="ADA",
                content="Mobility accommodations require provider referral.",
                score=5.2,
            )
        ],
        rag_confidence=0.85,
        formatted_context="### [ADA-101] Reasonable Accommodation",
    )
    low_conf_rag = RetrievalResult(
        citations=[],
        rag_confidence=0.35,
        formatted_context="",
    )

    # 1. Model returns Green despite phi_leak_detected=True -> enforced Red
    _mock_ollama_json(
        '{"triageTier": "Routine", "riskLevel": "Green", '
        '"urgentClinicalFlag": false, '
        '"citedSummary": "Summary [ADA-101].", '
        '"missingDocuments": [], '
        '"recommendedAction": "Proceed."}'
    )
    phi_res = classify_intake(
        redacted_notes="Redacted [REDACTED_SSN] in intake.",
        requested_accommodation="Extended scheduling",
        documents_attached=["referral.pdf"],
        rag_result=high_conf_rag,
        phi_leak_detected=True,
    )
    assert phi_res.riskLevel == "Red"
    assert phi_res.fallbackUsed is False

    # 2. Model returns Yellow despite urgentClinicalFlag=True -> enforced Red
    _mock_ollama_json(
        '{"triageTier": "Expedited", "riskLevel": "Yellow", '
        '"urgentClinicalFlag": true, '
        '"citedSummary": "Urgent case [ADA-101].", '
        '"missingDocuments": [], '
        '"recommendedAction": "Expedite."}'
    )
    urgent_res = classify_intake(
        redacted_notes="Severe acute chest tightness.",
        requested_accommodation="Emergency cardiac evaluation",
        documents_attached=["intake.pdf"],
        rag_result=high_conf_rag,
        phi_leak_detected=False,
    )
    assert urgent_res.riskLevel == "Red"
    assert urgent_res.fallbackUsed is False

    # 3. Model returns Green despite low rag_confidence (< 0.6) -> enforced Yellow
    _mock_ollama_json(
        '{"triageTier": "Routine", "riskLevel": "Green", '
        '"urgentClinicalFlag": false, '
        '"citedSummary": "Low confidence summary.", '
        '"missingDocuments": [], '
        '"recommendedAction": "Review."}'
    )
    low_conf_res = classify_intake(
        redacted_notes="Unusual accommodation request.",
        requested_accommodation="Custom support",
        documents_attached=["note.pdf"],
        rag_result=low_conf_rag,
        phi_leak_detected=False,
    )
    assert low_conf_res.riskLevel == "Yellow"
    assert low_conf_res.fallbackUsed is False


def test_audit_post_get_and_mcp_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "test_audit.db"
    monkeypatch.setenv("AUDIT_DB_PATH", str(db_file))

    client = TestClient(app)

    payload = {
        "case_id": "CASE-2026-003",
        "record_type": "triage",
        "triage_tier": "Expedited",
        "risk_level": "RED",
        "phi_leak_detected": True,
        "rag_confidence": 0.88,
        "citations": ["[ADA-101]", "[HIPAA-IR-01]"],
        "escalated": True,
        "compliance_decision": "Cleared to Proceed",
        "hitl_decision": "Approve",
        "reviewer_name": "Dr. Reviewer",
        "reviewer_notes": "Verified redaction and expedited cardiology.",
    }

    # POST /audit
    post_resp = client.post("/audit", json=payload)
    assert post_resp.status_code == 200
    created = post_resp.json()
    assert created["case_id"] == "CASE-2026-003"
    assert created["prev_hash"] == "GENESIS"
    assert len(created["record_hash"]) == 64

    # GET /audit
    list_resp = client.get("/audit?limit=10")
    assert list_resp.status_code == 200
    listed = list_resp.json()
    assert len(listed) == 1
    assert listed[0]["record_hash"] == created["record_hash"]

    # GET /audit/{case_id}
    case_resp = client.get("/audit/CASE-2026-003")
    assert case_resp.status_code == 200
    case_records = case_resp.json()
    assert len(case_records) == 1
    assert case_records[0]["case_id"] == "CASE-2026-003"

    # GET /audit/summary/compliance (must not collide with /audit/{case_id})
    summary_resp = client.get("/audit/summary/compliance")
    assert summary_resp.status_code == 200
    summary = summary_resp.json()
    assert summary["total_records"] == 1
    assert summary["escalated_records"] == 1
    assert summary["red_risk_records"] == 1
    assert summary["phi_leak_records"] == 1
    assert summary["chain_valid"] is True

    # MCP tool functions return matching data
    mcp_list = list_audit_records(limit=20)
    assert len(mcp_list) == 1
    assert mcp_list[0]["record_hash"] == created["record_hash"]

    mcp_case = get_case_audit("CASE-2026-003")
    assert len(mcp_case) == 1
    assert mcp_case[0]["case_id"] == "CASE-2026-003"

    mcp_summary = get_compliance_summary()
    assert mcp_summary == summary
