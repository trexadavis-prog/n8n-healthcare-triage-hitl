"""FastAPI service for synthetic PHI redaction, Hybrid RAG, Ollama triage, and audit log."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

from app.audit import AuditRecordIn, AuditStore
from app.llm import TriageClassification, classify_intake
from app.rag import HybridRetriever, RetrievalResult
from app.redactor import RedactionResult, redact_phi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

app = FastAPI(
    title="Healthcare Accommodation Triage & Compliance Service",
    version="1.0.0",
)


class RedactRequest(BaseModel):
    text: str


class RagQueryRequest(BaseModel):
    query: str
    top_k: int = Field(default=3, ge=1, le=10)


class TriageClassifyRequest(BaseModel):
    redacted_notes: str
    requested_accommodation: str
    documents_attached: list[str] = Field(default_factory=list)
    phi_leak_detected: bool = False
    rag_result: RetrievalResult | None = None
    top_k: int = Field(default=3, ge=1, le=10)


@lru_cache(maxsize=1)
def _get_eligibility_retriever() -> HybridRetriever:
    return HybridRetriever(DATA_DIR / "eligibility_guidelines.json")


@lru_cache(maxsize=1)
def _get_runbook_retriever() -> HybridRetriever:
    return HybridRetriever(DATA_DIR / "compliance_runbooks.json")


def _get_audit_store() -> AuditStore:
    db_path = os.getenv("AUDIT_DB_PATH", "./data/audit.db")
    return AuditStore(Path(db_path))


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "ollama_base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "ollama_model": os.getenv("OLLAMA_MODEL", "qwen2.5-coder:3b"),
    }


@app.post("/redact", response_model=RedactionResult)
def redact_endpoint(req: RedactRequest) -> RedactionResult:
    return redact_phi(req.text)


@app.post("/rag/eligibility", response_model=RetrievalResult)
def rag_eligibility_endpoint(req: RagQueryRequest) -> RetrievalResult:
    return _get_eligibility_retriever().retrieve(req.query, top_k=req.top_k)


@app.post("/rag/runbook", response_model=RetrievalResult)
def rag_runbook_endpoint(req: RagQueryRequest) -> RetrievalResult:
    return _get_runbook_retriever().retrieve(req.query, top_k=req.top_k)


@app.post("/triage/classify", response_model=TriageClassification)
def triage_classify_endpoint(req: TriageClassifyRequest) -> TriageClassification:
    rag_result = req.rag_result
    if rag_result is None:
        query = f"{req.requested_accommodation} {req.redacted_notes}".strip()
        rag_result = _get_eligibility_retriever().retrieve(query, top_k=req.top_k)

    return classify_intake(
        redacted_notes=req.redacted_notes,
        requested_accommodation=req.requested_accommodation,
        documents_attached=req.documents_attached,
        rag_result=rag_result,
        phi_leak_detected=req.phi_leak_detected,
    )


@app.post("/audit")
def create_audit_record(record: AuditRecordIn) -> dict[str, Any]:
    return _get_audit_store().append(record)


@app.get("/audit")
def list_audit_endpoint(
    limit: int = Query(default=50, ge=1, le=500),
) -> list[dict[str, Any]]:
    return _get_audit_store().list_records(limit=limit)


@app.get("/audit/summary/compliance")
def audit_compliance_summary() -> dict[str, Any]:
    return _get_audit_store().compliance_summary()


@app.get("/audit/{case_id}")
def get_case_audit_endpoint(case_id: str) -> list[dict[str, Any]]:
    return _get_audit_store().get_case(case_id)
