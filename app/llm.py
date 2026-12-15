"""Local Ollama structured JSON classifier with deterministic fallback.

Calls Ollama `/api/chat` with `format: "json"` and validates output into
`TriageClassification`. Never raises on connection, timeout, or parse errors —
falls back deterministically to a safe, HITL-routable classification.
"""

from __future__ import annotations

import json
import os
from typing import Literal

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.rag import RetrievalResult


class TriageClassification(BaseModel):
    """Structured triage classification and cited summary for an intake case."""

    triageTier: Literal["Routine", "Expedited", "Missing Docs"]
    riskLevel: Literal["Green", "Yellow", "Red"]
    urgentClinicalFlag: bool
    citedSummary: str
    missingDocuments: list[str] = Field(default_factory=list)
    recommendedAction: str
    fallbackUsed: bool = False


_URGENT_KEYWORDS: tuple[str, ...] = (
    "urgent",
    "emergency",
    "chest tightness",
    "chest pain",
    "shortness of breath",
    "acute distress",
    "severe acute",
    "dizziness",
    "cardiac",
    "crisis",
    "suicidal",
)

_SYSTEM_PROMPT = """You are a healthcare accommodation intake triage assistant.
Analyze the REDACTED intake notes, requested accommodation, attached documents,
and retrieved regulatory guidelines. Return ONLY a valid JSON object matching
this exact schema:
{
  "triageTier": "Routine" | "Expedited" | "Missing Docs",
  "riskLevel": "Green" | "Yellow" | "Red",
  "urgentClinicalFlag": boolean,
  "citedSummary": "Concise clinical/accommodation summary citing exact [SECTION-ID] tags from the guidelines",
  "missingDocuments": ["string"],
  "recommendedAction": "Concrete next step for the clinical or compliance coordinator"
}
Rules:
- Never invent PHI or patient identifiers.
- If phi_leak_detected is true or urgentClinicalFlag is true, set riskLevel to "Red".
- If required supporting documentation is missing and not clinically urgent, set triageTier to "Missing Docs" and riskLevel to at least "Yellow".
- Always cite relevant [SECTION-ID] tags from the retrieved guidelines in citedSummary."""


def _deterministic_fallback(
    redacted_notes: str,
    requested_accommodation: str,
    documents_attached: list[str],
    rag_result: RetrievalResult,
    phi_leak_detected: bool,
) -> TriageClassification:
    """Rule-based fallback when Ollama is unreachable or returns invalid JSON."""
    combined = f"{redacted_notes} {requested_accommodation}".lower()
    urgent_clinical_flag = any(keyword in combined for keyword in _URGENT_KEYWORDS)

    missing_documents: list[str] = []
    if not documents_attached:
        missing_documents.append("provider_referral_or_medical_documentation")

    if urgent_clinical_flag:
        triage_tier: Literal["Routine", "Expedited", "Missing Docs"] = "Expedited"
    elif missing_documents:
        triage_tier = "Missing Docs"
    else:
        triage_tier = "Routine"

    if phi_leak_detected or urgent_clinical_flag:
        risk_level: Literal["Green", "Yellow", "Red"] = "Red"
    else:
        risk_level = "Yellow"

    section_ids = [chunk.section_id for chunk in rag_result.citations if chunk.section_id]
    citations_str = ", ".join(section_ids) if section_ids else "no matching guideline sections"

    if urgent_clinical_flag and phi_leak_detected:
        cited_summary = (
            f"Urgent clinical alert and synthetic PHI exposure detected for requested "
            f"accommodation ({requested_accommodation}). Applicable guidance: {citations_str}."
        )
        recommended_action = (
            "Escalate immediately to compliance and clinical director for urgent clinical "
            "and PHI redaction review (deterministic fallback)."
        )
    elif urgent_clinical_flag:
        cited_summary = (
            f"Urgent clinical indicators identified for requested accommodation "
            f"({requested_accommodation}). Applicable guidance: {citations_str}."
        )
        recommended_action = (
            "Expedite for immediate clinical director and HITL review (deterministic fallback)."
        )
    elif phi_leak_detected:
        cited_summary = (
            f"Synthetic PHI redaction triggered during intake for requested accommodation "
            f"({requested_accommodation}). Applicable guidance: {citations_str}."
        )
        recommended_action = (
            "Escalate to compliance HITL gate for redaction verification before proceeding "
            "(deterministic fallback)."
        )
    elif missing_documents:
        cited_summary = (
            f"Incomplete accommodation intake ({requested_accommodation}) with no supporting "
            f"documents attached. Applicable guidance: {citations_str}."
        )
        recommended_action = (
            "Route to HITL reviewer to request supporting provider referral or medical "
            "documentation (deterministic fallback)."
        )
    else:
        cited_summary = (
            f"Accommodation intake ({requested_accommodation}) with {len(documents_attached)} "
            f"attached document(s). Applicable guidance: {citations_str}."
        )
        recommended_action = (
            "Route to clinical HITL reviewer for standard accommodation approval "
            "(deterministic fallback)."
        )

    return TriageClassification(
        triageTier=triage_tier,
        riskLevel=risk_level,
        urgentClinicalFlag=urgent_clinical_flag,
        citedSummary=cited_summary,
        missingDocuments=missing_documents,
        recommendedAction=recommended_action,
        fallbackUsed=True,
    )


def classify_intake(
    redacted_notes: str,
    requested_accommodation: str,
    documents_attached: list[str],
    rag_result: RetrievalResult,
    phi_leak_detected: bool,
) -> TriageClassification:
    """Classify a redacted intake case via local Ollama with deterministic fallback."""
    ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:3b")
    try:
        ollama_timeout = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "30.0"))
    except ValueError:
        ollama_timeout = 30.0

    user_prompt = (
        f"Requested Accommodation: {requested_accommodation}\n"
        f"Documents Attached: {json.dumps(documents_attached)}\n"
        f"PHI Leak Detected: {phi_leak_detected}\n"
        f"RAG Confidence: {rag_result.rag_confidence}\n\n"
        f"Redacted Notes:\n{redacted_notes}\n\n"
        f"Retrieved Guidelines:\n{rag_result.formatted_context or 'None retrieved.'}"
    )

    payload = {
        "model": ollama_model,
        "stream": False,
        "format": "json",
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }

    try:
        response = httpx.post(
            f"{ollama_base_url}/api/chat",
            json=payload,
            timeout=ollama_timeout,
        )
        response.raise_for_status()
        body = response.json()
        raw_content = body["message"]["content"]
        parsed = json.loads(raw_content) if isinstance(raw_content, str) else raw_content
        if not isinstance(parsed, dict):
            raise ValueError("Ollama response content is not a JSON object")
        parsed["fallbackUsed"] = False
        result = TriageClassification.model_validate(parsed)
        if phi_leak_detected or result.urgentClinicalFlag:
            result.riskLevel = "Red"
        elif rag_result.rag_confidence < 0.6 and result.riskLevel == "Green":
            result.riskLevel = "Yellow"
        return result
    except (
        httpx.HTTPError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
        ValueError,
        ValidationError,
    ):
        return _deterministic_fallback(
            redacted_notes=redacted_notes,
            requested_accommodation=requested_accommodation,
            documents_attached=documents_attached,
            rag_result=rag_result,
            phi_leak_detected=phi_leak_detected,
        )
