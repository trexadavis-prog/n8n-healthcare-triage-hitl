"""Tests for deterministic synthetic PHI redactor."""

import pytest
from app.redactor import RedactionResult, redact_phi


def test_redacts_all_phi_patterns_and_preserves_case_ids():
    raw_text = (
        "Case CASE-2026-001 per guideline [ADA-101]: Patient with SSN 123-45-6789, "
        "DOB 04/12/1988, phone (555) 234-5678, email jane.doe@example.org, MRN-998877. "
        "Requesting mobility accommodation."
    )

    result = redact_phi(raw_text)

    assert isinstance(result, RedactionResult)
    assert result.phi_leak_detected is True
    assert result.redaction_count == 5

    # Check redacted placeholders
    assert "[REDACTED_SSN]" in result.redacted_text
    assert "[REDACTED_DOB]" in result.redacted_text
    assert "[REDACTED_PHONE]" in result.redacted_text
    assert "[REDACTED_EMAIL]" in result.redacted_text
    assert "[REDACTED_MRN]" in result.redacted_text

    # Check cleartext values are absent
    assert "123-45-6789" not in result.redacted_text
    assert "04/12/1988" not in result.redacted_text
    assert "(555) 234-5678" not in result.redacted_text
    assert "jane.doe@example.org" not in result.redacted_text
    assert "MRN-998877" not in result.redacted_text

    # Check non-PHI case IDs and guideline tags are preserved intact
    assert "CASE-2026-001" in result.redacted_text
    assert "[ADA-101]" in result.redacted_text

    # Check redacted fields list
    expected_fields = {"SSN", "DOB", "PHONE", "EMAIL", "MRN"}
    assert set(field.upper() for field in result.redacted_fields) == expected_fields


def test_clean_text_has_no_phi_flag():
    clean_text = (
        "Applicant CASE-2026-001 requests accommodation support for upcoming "
        "multidisciplinary clinical evaluations per guideline [ADA-101]. "
        "Licensed provider referral letter attached confirming mobility limitations."
    )

    result = redact_phi(clean_text)

    assert isinstance(result, RedactionResult)
    assert result.phi_leak_detected is False
    assert result.redaction_count == 0
    assert result.redacted_fields == []
    assert result.redacted_text == clean_text


def test_redacts_multiple_occurrences_and_phone_formats():
    text = (
        "Primary phone 555-234-5678, alt phone +1 (555) 876-5432. "
        "Patient SSN 123-45-6789 and spouse SSN 987-65-4321. "
        "MRN: MRN-123456. Case CASE-2026-003."
    )

    result = redact_phi(text)

    assert result.phi_leak_detected is True
    assert result.redaction_count == 5
    assert result.redacted_text.count("[REDACTED_PHONE]") == 2
    assert result.redacted_text.count("[REDACTED_SSN]") == 2
    assert result.redacted_text.count("[REDACTED_MRN]") == 1
    assert "CASE-2026-003" in result.redacted_text


def test_empty_text():
    result = redact_phi("")

    assert result.phi_leak_detected is False
    assert result.redaction_count == 0
    assert result.redacted_fields == []
    assert result.redacted_text == ""


def test_synthetic_fixtures_redaction():
    import json
    from pathlib import Path

    fixtures_dir = Path(__file__).parent.parent / "data" / "fixtures"

    # Green case has no PHI
    with open(fixtures_dir / "case_green_routine.json") as f:
        green = json.load(f)
    res_green = redact_phi(green["rawNotes"])
    assert res_green.phi_leak_detected is False
    assert res_green.redaction_count == 0

    # Yellow case has no PHI
    with open(fixtures_dir / "case_yellow_missing_docs.json") as f:
        yellow = json.load(f)
    res_yellow = redact_phi(yellow["rawNotes"])
    assert res_yellow.phi_leak_detected is False
    assert res_yellow.redaction_count == 0

    # Red case has SSN, DOB, phone, email, MRN
    with open(fixtures_dir / "case_red_phi_urgent.json") as f:
        red = json.load(f)
    res_red = redact_phi(red["rawNotes"])
    assert res_red.phi_leak_detected is True
    assert res_red.redaction_count == 5
    assert "[REDACTED_SSN]" in res_red.redacted_text
    assert "[REDACTED_DOB]" in res_red.redacted_text
    assert "[REDACTED_PHONE]" in res_red.redacted_text
    assert "[REDACTED_EMAIL]" in res_red.redacted_text
    assert "[REDACTED_MRN]" in res_red.redacted_text
    assert set(res_red.redacted_fields) == {"SSN", "DOB", "PHONE", "EMAIL", "MRN"}

