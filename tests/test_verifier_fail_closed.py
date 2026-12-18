"""Regression tests: verifier output that is empty, cut off, off-spec or an explicit FAIL is never PASS."""
from __future__ import annotations

import json

import pytest

from pipeline.helpers import extract_json, extract_json_payload_checked
from pipeline.models import GPT2ResponseSchema
from pipeline.verifier import parse_gpt2, parse_gpt2_structured


def _types(findings: list[dict]) -> list[str]:
    return [f["type"] for f in findings]


class TestIncompleteOutputIsNotPass:
    @pytest.mark.parametrize("raw", [
        "{}",
        json.dumps({"claim_table": [], "findings": []}),
        json.dumps({"claim_table": [], "findings": [], "verdict": ""}),
        json.dumps({"claim_table": [], "findings": [], "verdict": "MAYBE"}),
        json.dumps({"claim_table": [], "findings": [], "verdict": None}),
    ])
    def test_missing_or_invalid_verdict_fails(self, raw: str):
        _, violations, verdict, findings, _ = parse_gpt2(raw)
        assert verdict == "FAIL"
        assert "GPT-2 parse error" in violations
        assert any(f["severity"] == "hard" for f in findings)

    @pytest.mark.parametrize("raw", [
        '{"reasoning_trace": ["step 1: the 87% statistic has no source", "step 2: this is a T1 fabric',
        '{"reasoning_trace": ["x"], "claim_table": [{"claim": "87% of users", '
        '"category": "Unsupported", "justification": "no sou',
        '{"claim_table": [], "findings": [], "verdict": "PASS"',
    ])
    def test_truncated_output_fails(self, raw: str):
        _, violations, verdict, _, _ = parse_gpt2(raw)
        assert verdict == "FAIL"
        assert "GPT-2 parse error" in violations

    @pytest.mark.parametrize("raw", ["", "   ", "I cannot verify this content.", "[]"])
    def test_empty_or_non_object_output_fails(self, raw: str):
        _, violations, verdict, _, _ = parse_gpt2(raw)
        assert verdict == "FAIL"


class TestExplicitFailIsHonoured:
    def test_fail_with_no_findings(self):
        raw = json.dumps({"claim_table": [], "findings": [], "verdict": "FAIL"})
        _, violations, verdict, _, _ = parse_gpt2(raw)
        assert verdict == "FAIL"
        assert violations == ["Verifier verdict FAIL"]

    def test_fail_with_findings_under_unknown_key(self):
        raw = json.dumps({
            "tripwires": [{"type": "T1", "severity": "hard", "detail": "x"}],
            "verdict": "fail ",
        })
        assert parse_gpt2(raw)[2] == "FAIL"

    @pytest.mark.parametrize("tier", ["strict", "standard", "light"])
    def test_fail_survives_every_tier(self, tier: str):
        raw = json.dumps({"claim_table": [], "findings": [], "verdict": "FAIL"})
        assert parse_gpt2(raw, tier=tier)[2] == "FAIL"

    def test_structured_parser_honours_fail(self):
        parsed = GPT2ResponseSchema(claim_table=[], findings=[], verdict="FAIL")
        _, violations, verdict, _, _ = parse_gpt2_structured(parsed)
        assert verdict == "FAIL"
        assert violations == ["Verifier verdict FAIL"]


class TestOffSpecSeverityFailsClosed:
    @pytest.mark.parametrize("severity", ["critical", "HARD ", "high", "Severe"])
    def test_unknown_type_with_off_spec_severity_is_hard(self, severity: str):
        raw = json.dumps({
            "findings": [{"type": "Hallucinated entity", "severity": severity, "detail": "x"}],
            "verdict": "PASS",
        })
        _, _, verdict, findings, _ = parse_gpt2(raw)
        assert verdict == "FAIL"
        assert findings[0]["severity"] == "hard"


class TestDocumentedCalibrationStillApplies:
    """The happy path and the Audit v7 tier calibrations keep producing PASS."""

    def test_clean_pass(self):
        raw = json.dumps({
            "claim_table": [{"claim": "Water boils at 100C at sea level.", "category": "Observed",
                             "justification": "Well established."}],
            "findings": [],
            "verdict": "PASS",
        })
        _, violations, verdict, findings, _ = parse_gpt2(raw)
        assert (verdict, violations, findings) == ("PASS", [], [])

    def test_clean_structured_pass(self):
        parsed = GPT2ResponseSchema(claim_table=[], findings=[], verdict="PASS")
        assert parse_gpt2_structured(parsed)[2] == "PASS"

    def test_stylistic_tripwire_reported_hard_is_still_soft(self):
        raw = json.dumps({
            "findings": [{"type": "T5", "severity": "hard", "detail": "Unasked steps."}],
            "verdict": "FAIL",
        })
        _, _, verdict, findings, _ = parse_gpt2(raw)
        assert verdict == "PASS"
        assert _types(findings) == ["T5"]

    def test_tier_soft_threshold_still_applies(self):
        raw = json.dumps({
            "findings": [
                {"type": "Overconfidence", "severity": "soft", "detail": "A"},
                {"type": "Missing jurisdiction", "severity": "soft", "detail": "B"},
                {"type": "Unacknowledged conflict", "severity": "soft", "detail": "C"},
            ],
            "verdict": "FAIL",
        })
        assert parse_gpt2(raw, tier="standard")[2] == "PASS"


class TestExtractJsonPayloadChecked:
    def test_complete_json_is_not_marked_repaired(self):
        assert extract_json_payload_checked('```json\n{"a": 1}\n```') == ({"a": 1}, False)

    def test_truncated_json_is_marked_repaired(self):
        payload, repaired = extract_json_payload_checked('{"a": [1, 2')
        assert payload == {"a": [1, 2]}
        assert repaired is True

    def test_extract_json_still_repairs(self):
        assert extract_json('{"a": [1, 2') == {"a": [1, 2]}
