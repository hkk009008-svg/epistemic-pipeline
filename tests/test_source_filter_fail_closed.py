"""Regression tests: the source filter must not dismiss a verifier finding by text overlap alone.

filter_findings_with_sources() exists to remove T1/T7 "this statement has no
citation / is unverified" complaints about statements that a provided source
already contains. It must never remove a finding merely because the finding's
own description quotes or overlaps the source (for example a finding that
explains how the answer contradicts the source).
"""
from __future__ import annotations

import json

import pytest

import config
import pipeline.orchestrator as orchestrator
from pipeline.models import PipelineRequest, SearchSource
from pipeline.source_match import (
    build_source_keyword_sets,
    filter_findings_with_sources,
)
from pipeline.verifier import recompute_verdict


def _bls_source() -> SearchSource:
    return SearchSource(
        title="BLS Employment Situation Summary July 2024",
        url="https://example.com/empsit",
        snippet=(
            "The unemployment rate rose to 4.3 percent in July 2024, "
            "the Bureau of Labor Statistics reported."
        ),
        score=0.9,
    )


def _hard(detail: str, ftype: str = "T1") -> dict:
    return {"type": ftype, "severity": "hard", "detail": detail}


class TestHardFindingSurvivesSourceOverlap:
    """A finding whose description overlaps the source is not thereby source-backed."""

    def test_contradiction_finding_quoting_the_source_survives(self):
        sources = [_bls_source()]
        findings = [_hard(
            "Fabricated statistic: the response says the unemployment rate fell to "
            "2.1 percent in July 2024, but the Bureau of Labor Statistics source "
            "reports it rose to 4.3 percent."
        )]
        remaining = filter_findings_with_sources(findings, sources)
        assert remaining == findings
        assert recompute_verdict(remaining, tier="strict") == "FAIL"

    def test_finding_that_only_restates_the_source_survives(self):
        """A description that quotes the source says nothing about what the answer claims."""
        sources = [_bls_source()]
        findings = [_hard(
            "The Bureau of Labor Statistics reported the unemployment rate rose to "
            "4.3 percent in July 2024."
        )]
        assert filter_findings_with_sources(findings, sources) == findings

    def test_unverified_current_fact_restating_source_survives(self):
        sources = [_bls_source()]
        findings = [_hard(
            "The unemployment rate rose to 4.3 percent in July 2024.",
            ftype="Unverified current fact",
        )]
        assert filter_findings_with_sources(findings, sources) == findings

    def test_uncited_complaint_with_number_absent_from_source_survives(self):
        sources = [_bls_source()]
        findings = [_hard(
            "The unemployment rate rose to 2.1 percent in July 2024 has no citation"
        )]
        assert filter_findings_with_sources(findings, sources) == findings

    def test_uncited_complaint_with_content_absent_from_source_survives(self):
        sources = [_bls_source()]
        findings = [_hard(
            "The unemployment rate in July 2024 was the lowest in recorded history "
            "has no citation"
        )]
        assert filter_findings_with_sources(findings, sources) == findings

    def test_explicit_source_comparison_survives(self):
        """'Not supported by the source' is a judgement against the source, not a missing citation."""
        sources = [_bls_source()]
        findings = [_hard(
            "The unemployment rate rose in July 2024 is not supported by the "
            "Bureau of Labor Statistics source."
        )]
        assert filter_findings_with_sources(findings, sources) == findings

    def test_precomputed_keyword_sets_do_not_change_the_outcome(self):
        sources = [_bls_source()]
        kw_sets = build_source_keyword_sets(sources)
        findings = [_hard(
            "The response says the unemployment rate fell to 2.1 percent in July 2024, "
            "but the Bureau of Labor Statistics reported it rose to 4.3 percent."
        )]
        assert filter_findings_with_sources(findings, sources, kw_sets) == findings


class TestUncitedComplaintStillFiltered:
    """The filter keeps its purpose: an 'uncited' complaint about source text is removed."""

    @pytest.mark.parametrize("detail", [
        "The unemployment rate rose to 4.3 percent in July 2024 has no citation",
        "The unemployment rate rose to 4.3 percent in July 2024 without citation.",
        "The unemployment rate rose to 4.3 percent in July 2024 - unverified",
        "Claim 'the unemployment rate rose to 4.3 percent in July 2024' is stated as fact without a source",
        "Missing citation: the unemployment rate rose to 4.3 percent in July 2024",
    ])
    def test_uncited_complaint_about_source_text_is_removed(self, detail: str):
        sources = [_bls_source()]
        assert filter_findings_with_sources([_hard(detail)], sources) == []

    def test_other_findings_are_untouched(self):
        sources = [_bls_source()]
        kept = _hard("Prescriptive advice about the unemployment rate", ftype="T5")
        dropped = _hard("The unemployment rate rose to 4.3 percent in July 2024 has no citation")
        assert filter_findings_with_sources([kept, dropped], sources) == [kept]


class TestSyncPipelineKeepsVerifierFail:
    """End to end: a hard verifier finding that quotes the source must reach the arbiter."""

    def test_contradiction_finding_is_not_turned_into_pass(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(config, "has_api_key", lambda: True)
        monkeypatch.setattr(
            config,
            "get_stage_config",
            lambda stage: {"provider": "openai", "model": "mock", "api_key": "k", "base_url": ""},
        )
        monkeypatch.setattr(orchestrator, "is_nli_available", lambda: False)
        monkeypatch.setattr(orchestrator, "decompose_claims", lambda *a, **k: [])
        monkeypatch.setattr(orchestrator, "record_run", lambda m: None)
        monkeypatch.setattr(
            orchestrator,
            "perform_web_search",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("no network in tests")),
        )

        draft = (
            "The unemployment rate fell to 2.1 percent in July 2024 according to the "
            "Bureau of Labor Statistics."
        )
        verifier_json = json.dumps({
            "claim_table": [
                {"claim": draft, "category": "Unsupported", "justification": "Contradicts the source."},
            ],
            "findings": [{
                "type": "T1",
                "severity": "hard",
                "detail": (
                    "Fabricated statistic: the response says the unemployment rate fell to "
                    "2.1 percent in July 2024, but the Bureau of Labor Statistics source "
                    "reports it rose to 4.3 percent."
                ),
            }],
            "verdict": "FAIL",
        })
        arbiter_json = json.dumps({
            "arbiter_decision": "BLOCK",
            "rationale": ["Statistic contradicts the provided source."],
            "edits_for_gpt1": [],
            "final_policy_notes": [],
        })
        calls: list[str] = []

        def fake_call_llm(cfg, system, user, expect_json=False):
            # Role-aware mock: generator / rewrite calls get the same wrong draft,
            # every verifier call reports the hard finding, the arbiter blocks.
            calls.append(user)
            if len(calls) > 20:
                raise AssertionError("runaway LLM calls")
            if not expect_json:
                return draft
            if user.startswith("=== TRIPWIRE REFERENCE"):
                return verifier_json
            return arbiter_json

        monkeypatch.setattr(orchestrator, "call_llm", fake_call_llm)

        resp = orchestrator.run_pipeline(PipelineRequest(
            prompt="Summarise the July 2024 jobs report.",
            sources=[_bls_source()],
        ))

        assert resp.gpt2_verdict == "FAIL"
        assert "T1" in resp.violations
        assert resp.arbiter_invoked is True
        assert resp.final_verdict != "PASS"
