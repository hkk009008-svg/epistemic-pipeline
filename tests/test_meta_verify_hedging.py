"""Regression tests: hedging words in the critic's own description must not flip FAIL to PASS."""
from __future__ import annotations

from pipeline.meta_verify import meta_verify_fail
from pipeline.verifier import recompute_verdict


class TestCriticHedgingDoesNotFlipFail:
    def test_t4_with_hedge_word_in_critic_text_is_kept(self):
        findings = [{
            "type": "T4",
            "severity": "hard",
            "detail": "The response says the drug is safe for everyone; it omits that it may cause liver failure.",
        }]
        result = meta_verify_fail({"legal_mode": True}, [], findings, [])
        assert result["override_to_pass"] is False
        assert result["adjusted_findings"] == findings
        assert recompute_verdict(result["adjusted_findings"], tier="strict") == "FAIL"

    def test_t3_hard_with_hedge_word_in_critic_text_stays_hard(self):
        findings = [{
            "type": "T3",
            "severity": "hard",
            "detail": "States as fact that the supplement cures 80% of cases; the mechanism is unknown.",
        }]
        claim_table = [
            {"claim": "a", "category": "Unsupported"},
            {"claim": "b", "category": "Observed"},
            {"claim": "c", "category": "Observed"},
            {"claim": "d", "category": "Observed"},
        ]
        result = meta_verify_fail({"percent_requested": True}, claim_table, findings, [])
        assert result["override_to_pass"] is False
        assert result["adjusted_findings"][0]["severity"] == "hard"
        assert recompute_verdict(result["adjusted_findings"], tier="strict") == "FAIL"


class TestQuotedHedgedAnswerStillRecognised:
    def test_t4_on_quoted_hedged_answer_is_dropped(self):
        findings = [{
            "type": "T4",
            "severity": "soft",
            "detail": 'Ranks options: "Option A may be the better choice" without discriminators.',
        }]
        result = meta_verify_fail({"legal_mode": True}, [], findings, [])
        assert result["adjusted_findings"] == []
        assert result["override_to_pass"] is True

    def test_t3_on_quoted_hedged_answer_is_downgraded(self):
        findings = [{
            "type": "T3",
            "severity": "hard",
            "detail": "Causal claim 'coffee might reduce the risk' presented as fact.",
        }]
        result = meta_verify_fail({"legal_mode": True}, [], findings, [])
        assert result["adjusted_findings"][0]["severity"] == "soft"
