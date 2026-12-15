"""Deterministic synthetic PHI redactor.

Detects and redacts synthetic Protected Health Information (PHI) patterns
including SSNs, MRNs, DOBs, emails, and US phone numbers while strictly
preserving clinical case identifiers (e.g. CASE-2026-001) and regulatory/guideline
citations (e.g. [ADA-101], [CMS-302]).
"""

from __future__ import annotations

import re
from pydantic import BaseModel, Field


class RedactionResult(BaseModel):
    """Result of deterministic synthetic PHI redaction."""

    redacted_text: str = Field(
        ..., description="Cleaned text with PHI replaced by deterministic tokens"
    )
    phi_leak_detected: bool = Field(
        ..., description="True if any synthetic PHI pattern was detected and redacted"
    )
    redacted_fields: list[str] = Field(
        default_factory=list,
        description="List of PHI field categories that were redacted (e.g. SSN, DOB)",
    )
    redaction_count: int = Field(
        ..., description="Total count of redacted PHI token instances"
    )


# Ordered compiled regex patterns: (category_name, pattern, replacement_token)
# Order per plan: SSN, MRN, DOB (contextual DOB/born or MM/DD/YYYY), email, US phone numbers
_SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

_MRN_PATTERN = re.compile(
    r"(?i)\bMRN[-:\s#]*(?:MRN[-:\s#]*)?[A-Za-z0-9]*\d+[A-Za-z0-9]*\b"
)

# DOB: Standard dates MM/DD/YYYY, YYYY-MM-DD, M/D/YYYY with lookarounds to prevent
# matching hyphenated identifiers like CASE-2026-001.
_DOB_NUMERIC_PATTERN = re.compile(
    r"(?<![A-Za-z0-9-])(?:\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b(?:19|20)\d{2}[/-]\d{1,2}[/-]\d{1,2}\b)(?![A-Za-z0-9-])"
)

# Contextual written DOB: e.g. "DOB: January 12, 1988" or "born on March 5, 1990"
_DOB_WRITTEN_PATTERN = re.compile(
    r"(?i)(\b(?:DOB|born(?:\s+on)?|date of birth)[:\s]+\s*)"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{1,2},?\s+\d{4}\b"
)

_EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

_PHONE_PATTERN = re.compile(
    r"(?:\+?1[-.\s]*)?(?:\(\d{3}\)[-.\s]*|\b\d{3}[-.\s]+)\d{3}[-.\s]+\d{4}\b"
)

_ORDERED_RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("SSN", _SSN_PATTERN, "[REDACTED_SSN]"),
    ("MRN", _MRN_PATTERN, "[REDACTED_MRN]"),
    ("DOB", _DOB_NUMERIC_PATTERN, "[REDACTED_DOB]"),
    ("DOB", _DOB_WRITTEN_PATTERN, r"\1[REDACTED_DOB]"),
    ("EMAIL", _EMAIL_PATTERN, "[REDACTED_EMAIL]"),
    ("PHONE", _PHONE_PATTERN, "[REDACTED_PHONE]"),
]


def redact_phi(text: str) -> RedactionResult:
    """Redacts synthetic PHI from input text and returns a structured RedactionResult."""
    if not text:
        return RedactionResult(
            redacted_text="",
            phi_leak_detected=False,
            redacted_fields=[],
            redaction_count=0,
        )

    redacted_text = text
    total_count = 0
    detected_fields: list[str] = []

    for field_name, pattern, replacement in _ORDERED_RULES:
        redacted_text, count = pattern.subn(replacement, redacted_text)
        if count > 0:
            total_count += count
            if field_name not in detected_fields:
                detected_fields.append(field_name)

    return RedactionResult(
        redacted_text=redacted_text,
        phi_leak_detected=total_count > 0,
        redacted_fields=detected_fields,
        redaction_count=total_count,
    )
