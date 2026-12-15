"""Tests for Hybrid BM25 + Token-Overlap RAG Retriever."""

from pathlib import Path
import pytest
from app.rag import CitationChunk, HybridRetriever, RetrievalResult

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ELIGIBILITY_PATH = DATA_DIR / "eligibility_guidelines.json"
RUNBOOKS_PATH = DATA_DIR / "compliance_runbooks.json"


def test_retrieves_ada_accommodation_citations():
    """Query 'mobility transport and extended appointment scheduling' returns

    [CMS-302] and [ADA-204] in top 3 with rag_confidence >= 0.6.
    """
    retriever = HybridRetriever(ELIGIBILITY_PATH)
    result = retriever.retrieve(
        "mobility transport and extended appointment scheduling",
        top_k=3,
    )

    assert isinstance(result, RetrievalResult)
    assert len(result.citations) <= 3
    assert result.rag_confidence >= 0.6

    top_section_ids = [c.section_id for c in result.citations]
    assert "[CMS-302]" in top_section_ids
    assert "[ADA-204]" in top_section_ids

    # Each citation chunk must be a CitationChunk
    for chunk in result.citations:
        assert isinstance(chunk, CitationChunk)
        assert chunk.section_id
        assert chunk.title
        assert chunk.category
        assert chunk.content
        assert chunk.score > 0.0

    # Formatted context contains sections
    assert "[CMS-302]" in result.formatted_context
    assert "[ADA-204]" in result.formatted_context


def test_retrieves_hipaa_runbook_citations():
    """Query 'unredacted SSN PHI leak containment' against compliance_runbooks.json

    returns [HIPAA-IR-01] as top citation.
    """
    retriever = HybridRetriever(RUNBOOKS_PATH)
    result = retriever.retrieve(
        "unredacted SSN PHI leak containment",
        top_k=3,
    )

    assert isinstance(result, RetrievalResult)
    assert len(result.citations) >= 1
    assert result.citations[0].section_id == "[HIPAA-IR-01]"
    assert result.rag_confidence >= 0.6
    assert "[HIPAA-IR-01]" in result.formatted_context


def test_empty_and_nonsense_query_returns_low_confidence():
    """Empty and nonsense queries return rag_confidence < 0.6 without raising."""
    retriever = HybridRetriever(ELIGIBILITY_PATH)

    empty_res = retriever.retrieve("", top_k=3)
    assert isinstance(empty_res, RetrievalResult)
    assert empty_res.rag_confidence < 0.6

    nonsense_res = retriever.retrieve("zxqjvplm", top_k=3)
    assert isinstance(nonsense_res, RetrievalResult)
    assert nonsense_res.rag_confidence < 0.6
