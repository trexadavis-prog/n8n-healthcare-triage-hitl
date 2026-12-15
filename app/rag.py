"""Hybrid BM25 + Token-Overlap RAG Retriever.

Combines Okapi BM25 scoring with exact keyword-overlap boosting to retrieve
citations from guideline and runbook corpora, producing normalized RAG confidence scores.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any
from pydantic import BaseModel, Field


class CitationChunk(BaseModel):
    """Retrieved citation chunk with source metadata and score."""

    section_id: str = Field(..., description="Section identifier, e.g. [ADA-101]")
    title: str = Field(..., description="Section title")
    category: str = Field(..., description="Corpus category")
    content: str = Field(..., description="Guideline or runbook body text")
    score: float = Field(..., description="Retrieval relevance score")


class RetrievalResult(BaseModel):
    """Aggregated retrieval result with citations and confidence score."""

    citations: list[CitationChunk] = Field(
        default_factory=list, description="Top-k retrieved citation chunks"
    )
    rag_confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Normalized RAG retrieval confidence score in [0.0, 1.0]",
    )
    formatted_context: str = Field(
        ..., description="Human/LLM-ready formatted citation block"
    )


def _tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric tokens."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


class HybridRetriever:
    """Hybrid BM25 and keyword-overlap retriever over JSON guideline/runbook corpora."""

    def __init__(
        self,
        corpus_path: Path | str,
        k1: float = 1.5,
        b: float = 0.75,
        keyword_boost: float = 2.0,
    ) -> None:
        self.corpus_path = Path(corpus_path)
        self.k1 = k1
        self.b = b
        self.keyword_boost = keyword_boost

        self.documents: list[dict[str, Any]] = self._load_corpus()
        self.doc_count = len(self.documents)

        # Pre-process document tokens, keywords, and BM25 stats
        self.doc_tokens: list[list[str]] = []
        self.doc_keywords: list[list[str]] = []
        self.doc_lengths: list[int] = []

        total_length = 0
        df: Counter[str] = Counter()

        for doc in self.documents:
            # Aggregate title, content, keywords, category, and section_id into document text
            keywords_list = doc.get("keywords", [])
            keywords_text = " ".join(keywords_list)
            doc_text = f"{doc.get('section_id', '')} {doc.get('title', '')} {doc.get('category', '')} {doc.get('content', '')} {keywords_text}"
            tokens = _tokenize(doc_text)
            self.doc_tokens.append(tokens)

            # Keep lowercase keywords for exact/substring matching
            clean_kw = [k.lower().strip() for k in keywords_list if k.strip()]
            self.doc_keywords.append(clean_kw)

            doc_len = len(tokens)
            self.doc_lengths.append(doc_len)
            total_length += doc_len

            # Track document frequency for unique terms
            for term in set(tokens):
                df[term] += 1

        self.avg_doc_len = (total_length / self.doc_count) if self.doc_count > 0 else 0.0

        # Precalculate IDF using standard BM25 formula with smoothing
        self.idf: dict[str, float] = {}
        for term, freq in df.items():
            # Standard Lucene/BM25 IDF: ln(1 + (N - df + 0.5) / (df + 0.5))
            self.idf[term] = math.log(1.0 + (self.doc_count - freq + 0.5) / (freq + 0.5))

    def _load_corpus(self) -> list[dict[str, Any]]:
        """Load JSON document corpus."""
        if not self.corpus_path.exists():
            raise FileNotFoundError(f"Corpus file not found: {self.corpus_path}")

        with open(self.corpus_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if not isinstance(data, list):
                raise ValueError("Expected JSON corpus to be a list of document objects")
            return data

    def retrieve(self, query: str, top_k: int = 3) -> RetrievalResult:
        """Retrieve top_k citations for a query using hybrid BM25 + keyword overlap."""
        query_tokens = _tokenize(query)
        if not query_tokens or self.doc_count == 0:
            return RetrievalResult(
                citations=[],
                rag_confidence=0.0,
                formatted_context="",
            )

        query_term_counts = Counter(query_tokens)
        query_lower = query.lower().strip()

        scores: list[float] = []
        for idx in range(self.doc_count):
            tokens = self.doc_tokens[idx]
            doc_len = self.doc_lengths[idx]
            term_freqs = Counter(tokens)

            # BM25 score
            bm25_score = 0.0
            matched_terms = 0
            for term, q_cnt in query_term_counts.items():
                if term in term_freqs:
                    matched_terms += 1
                    tf = term_freqs[term]
                    idf = self.idf.get(term, 0.0)
                    numerator = tf * (self.k1 + 1.0)
                    denominator = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / (self.avg_doc_len or 1.0)))
                    bm25_score += idf * (numerator / denominator)

            # Exact keyword overlap bonus
            keyword_bonus = 0.0
            doc_kw_list = self.doc_keywords[idx]
            for kw in doc_kw_list:
                # If multi-word keyword is in query or query is in keyword
                if kw in query_lower:
                    # Multi-token keyword match gets higher weight
                    kw_tokens = _tokenize(kw)
                    keyword_bonus += self.keyword_boost * (1.0 + len(kw_tokens) * 0.5)
                else:
                    # Partial token overlap
                    kw_tokens = _tokenize(kw)
                    matched_kw_tokens = sum(1 for t in kw_tokens if t in query_term_counts)
                    if matched_kw_tokens > 0:
                        keyword_bonus += (matched_kw_tokens / len(kw_tokens)) * 0.5

            total_score = bm25_score + keyword_bonus
            scores.append(total_score)

        # Rank documents by score descending
        ranked_indices = sorted(range(self.doc_count), key=lambda i: scores[i], reverse=True)

        top_indices = [i for i in ranked_indices[:top_k] if scores[i] > 0.0]

        top_score = scores[ranked_indices[0]] if scores else 0.0

        # Calculate normalized rag_confidence in [0.0, 1.0]
        # We use a smooth sigmoid-like transfer: confidence = 1 - exp(-top_score / scale)
        # We want meaningful queries (with BM25 + keyword hits, score ~ 5-10) to reach >= 0.6,
        # while nonsense or zero-hit queries remain near 0.0.
        if top_score <= 0.0:
            rag_confidence = 0.0
        else:
            # Scale factor chosen so that a score >= 3.5 gives confidence >= 0.6
            # 1 - exp(-3.5 / 3.8) = 1 - exp(-0.92) ≈ 0.60
            scale = 3.8
            raw_conf = 1.0 - math.exp(-top_score / scale)
            rag_confidence = round(max(0.0, min(1.0, raw_conf)), 4)

        citations: list[CitationChunk] = []
        formatted_blocks: list[str] = []

        for idx in top_indices:
            doc = self.documents[idx]
            chunk = CitationChunk(
                section_id=doc.get("section_id", ""),
                title=doc.get("title", ""),
                category=doc.get("category", ""),
                content=doc.get("content", ""),
                score=round(scores[idx], 4),
            )
            citations.append(chunk)

            block = (
                f"### {chunk.section_id} {chunk.title}\n"
                f"**Category:** {chunk.category} (Score: {chunk.score:.2f})\n"
                f"{chunk.content}"
            )
            formatted_blocks.append(block)

        formatted_context = "\n\n".join(formatted_blocks)

        return RetrievalResult(
            citations=citations,
            rag_confidence=rag_confidence,
            formatted_context=formatted_context,
        )
