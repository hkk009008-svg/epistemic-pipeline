"""Regression tests: no PASS without the verifier having checked the returned text.

Two paths used to return PASS for text GPT-2 never saw:

- the "current events without web search" fast path returned GPT-1's draft
  as PASS without calling the verifier at all;
- the arbiter's ALLOW_AS_UNKNOWN_ONLY branch had GPT-1 rewrite the answer and
  returned that rewrite as PASS ("arbiter-trusted") without verifying it.

Both now go through the verifier: they PASS only when it passes them and fail
closed otherwise. LLM calls are mocked; nothing reaches a real provider.
"""
from __future__ import annotations

import json

import pytest

import config
import pipeline.orchestrator as orchestrator
from pipeline.metrics import PipelineMetrics
from pipeline.models import GPT2ResponseSchema, GPT3ResponseSchema, PipelineRequest

CURRENT_EVENTS_PROMPT = "Who is the current mayor of Springfield right now?"
PLAIN_PROMPT = "Explain what a limited liability company is."
NOTE_FRAGMENT = "enable Tavily web search in Settings"

_DRAFT = (
    "Unknown(Actionable): my training data may be outdated, so the current office "
    "holder cannot be confirmed here. Check the city's official website.\n"
    "Confidence: Low"
)

_VERIFIER_PASS = json.dumps({
    "reasoning_trace": ["All time-sensitive claims are framed as Unknown."],
    "claim_table": [
        {"claim": "The current office holder cannot be confirmed here.",
         "category": "Unknown", "justification": "Framed as Unknown."},
    ],
    "findings": [],
    "verdict": "PASS",
})

_VERIFIER_FAIL = json.dumps({
    "reasoning_trace": ["A time-sensitive claim is stated as fact."],
    "claim_table": [
        {"claim": "Jane Doe is the mayor.", "category": "Observed",
         "justification": "Stated as current fact without a source."},
    ],
    "findings": [{
        "type": "Unverified current fact",
        "severity": "hard",
        "detail": "Current office holder stated as fact without a source.",
    }],
    "verdict": "FAIL",
})


def _arbiter(decision: str) -> str:
    return json.dumps({
        "arbiter_decision": decision,
        "rationale": ["mock"],
        "edits_for_gpt1": [],
        "final_policy_notes": [],
    })


def _patch_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "has_api_key", lambda: True)
    monkeypatch.setattr(config, "is_tavily_enabled", lambda: False)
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


def _fake_sync_llm(verifier_outputs: list[str], arbiter_output: str, calls: dict):
    """Role-aware mock: generator text, scripted verifier outputs, one arbiter answer."""
    def fake_call_llm(cfg, system, user, expect_json=False):
        calls["total"] = calls.get("total", 0) + 1
        if calls["total"] > 20:
            raise AssertionError("runaway LLM calls")
        if not expect_json:
            return _DRAFT
        if user.startswith("=== TRIPWIRE REFERENCE"):
            i = calls.get("verifier", 0)
            calls["verifier"] = i + 1
            return verifier_outputs[min(i, len(verifier_outputs) - 1)]
        calls["arbiter"] = calls.get("arbiter", 0) + 1
        return arbiter_output
    return fake_call_llm


# ---------------------------------------------------------------------------
# Sync pipeline (run_pipeline)
# ---------------------------------------------------------------------------

class TestSyncCurrentEventsWithoutSearch:

    def test_failing_answer_is_not_passed_unverified(self, monkeypatch: pytest.MonkeyPatch):
        _patch_sync(monkeypatch)
        calls: dict = {}
        monkeypatch.setattr(
            orchestrator, "call_llm", _fake_sync_llm([_VERIFIER_FAIL], _arbiter("BLOCK"), calls),
        )

        resp = orchestrator.run_pipeline(PipelineRequest(prompt=CURRENT_EVENTS_PROMPT))

        assert resp.prompt_flags["current_events"] is True
        assert resp.search_performed is False
        assert calls.get("verifier", 0) >= 1
        assert resp.final_verdict == "FAIL"
        assert resp.gpt2_verdict == "FAIL"
        assert resp.final_result == orchestrator._fail_message(resp.prompt_flags, False)
        assert "Tavily" in resp.final_result  # the current-events variant

    def test_verified_answer_passes_with_note(self, monkeypatch: pytest.MonkeyPatch):
        _patch_sync(monkeypatch)
        calls: dict = {}
        monkeypatch.setattr(
            orchestrator, "call_llm", _fake_sync_llm([_VERIFIER_PASS], _arbiter("BLOCK"), calls),
        )

        resp = orchestrator.run_pipeline(PipelineRequest(prompt=CURRENT_EVENTS_PROMPT))

        assert calls.get("verifier", 0) == 1
        assert calls.get("arbiter", 0) == 0
        assert resp.final_verdict == "PASS"
        assert resp.gpt2_verdict == "PASS"
        assert resp.final_result.count(NOTE_FRAGMENT) == 1


class TestSyncAllowAsUnknownOnly:

    def test_rewrite_failing_verification_is_not_passed(self, monkeypatch: pytest.MonkeyPatch):
        _patch_sync(monkeypatch)
        monkeypatch.setattr(orchestrator, "guard_arbiter_decision", lambda d, c, f: (d, []))
        calls: dict = {}
        monkeypatch.setattr(
            orchestrator, "call_llm",
            _fake_sync_llm([_VERIFIER_FAIL], _arbiter("ALLOW_AS_UNKNOWN_ONLY"), calls),
        )

        resp = orchestrator.run_pipeline(PipelineRequest(prompt=PLAIN_PROMPT))

        assert resp.arbiter_decision == "ALLOW_AS_UNKNOWN_ONLY"
        assert calls.get("verifier", 0) == 2  # initial answer + the rewrite
        assert resp.rewrite_verdict == "FAIL"
        assert resp.final_verdict == "FAIL"
        assert resp.final_result == orchestrator._fail_message(resp.prompt_flags, False)

    def test_rewrite_passing_verification_passes(self, monkeypatch: pytest.MonkeyPatch):
        _patch_sync(monkeypatch)
        monkeypatch.setattr(orchestrator, "guard_arbiter_decision", lambda d, c, f: (d, []))
        calls: dict = {}
        monkeypatch.setattr(
            orchestrator, "call_llm",
            _fake_sync_llm([_VERIFIER_FAIL, _VERIFIER_PASS], _arbiter("ALLOW_AS_UNKNOWN_ONLY"), calls),
        )

        resp = orchestrator.run_pipeline(PipelineRequest(prompt=PLAIN_PROMPT))

        assert calls.get("verifier", 0) == 2
        assert resp.rewrite_verdict == "PASS"
        assert resp.rewrite_gpt2_raw == _VERIFIER_PASS
        assert resp.final_verdict == "PASS"
        assert NOTE_FRAGMENT not in resp.final_result  # not a current-events prompt


# ---------------------------------------------------------------------------
# Async stages (run_pipeline_async)
# ---------------------------------------------------------------------------

class TestAsyncFastPath:

    @pytest.mark.asyncio
    async def test_current_events_without_search_is_not_an_early_pass(self):
        from pipeline.stages import stage_check_fast_paths

        state = {
            "flags": {"current_events": True},
            "gpt1_output": _DRAFT,
            "metrics": PipelineMetrics(request_id="t_fast", prompt_length=10),
            "search_performed": False,
            "tier": "strict",
            "prompt": CURRENT_EVENTS_PROMPT,
        }
        updates = await stage_check_fast_paths(state)
        assert "early_return" not in updates

    def test_base_response_adds_note_only_to_verified_pass(self):
        from pipeline.orchestrator import compute_confidence
        from pipeline.stages import _base_response

        state = {
            "prompt": CURRENT_EVENTS_PROMPT, "tier": "strict", "gpt1_output": _DRAFT,
            "flags": {"current_events": True},
            "search_kwargs": {"search_performed": False},
        }
        common = dict(
            gpt2_raw="{}", claim_table=[], violations=[], gpt2_verdict="PASS",
            sanitizer_applied=False, confidence=compute_confidence([]),
        )
        passed = _base_response(state, bypassed=False, final_verdict="PASS", final_result=_DRAFT, **common)
        failed = _base_response(state, bypassed=False, final_verdict="FAIL", final_result="NO PASS", **common)
        assert passed.final_result.count(NOTE_FRAGMENT) == 1
        assert NOTE_FRAGMENT not in failed.final_result


def _arbiter_state() -> dict:
    from pipeline.orchestrator import _noop_emit

    return {
        "emit": _noop_emit,
        "metrics": PipelineMetrics(request_id="t_arb", prompt_length=10),
        "gpt1_cfg": {"provider": "mock", "model": "mock"},
        "gpt2_cfg": {"provider": "mock", "model": "mock"},
        "gpt3_cfg": {"provider": "mock", "model": "mock"},
        "gpt1_system": "mock", "gpt2_system": "mock", "gpt3_system": "mock",
        "flags": {},
        "prompt": PLAIN_PROMPT,
        "sanitized_output": "An LLC is a company.",
        "gpt1_output": "An LLC is a company.",
        "gpt2_raw": _VERIFIER_FAIL,
        "gpt2_verdict": "FAIL",
        "gpt2_reasoning": [],
        "violations": ["Unverified current fact"],
        "claim_table": [],
        "findings": [{"type": "Unverified current fact", "severity": "hard", "detail": "x"}],
        "max_rewrite_loops": 2,
        "tier": "strict",
        "output_format": "auto",
        "search_performed": False,
        "search_sources": [],
    }


def _patch_async_arbiter(monkeypatch: pytest.MonkeyPatch, verifier: GPT2ResponseSchema, calls: dict) -> None:
    async def fake_structured(cfg, system, user, schema):
        if schema is GPT3ResponseSchema:
            return GPT3ResponseSchema(arbiter_decision="ALLOW_AS_UNKNOWN_ONLY", rationale=["mock"])
        calls["verifier"] = calls.get("verifier", 0) + 1
        return verifier

    async def fake_llm_async(cfg, system, user, **kwargs):
        return _DRAFT

    monkeypatch.setattr("pipeline.stages.call_llm_structured", fake_structured)
    monkeypatch.setattr("pipeline.stages.call_llm_async", fake_llm_async)
    monkeypatch.setattr("pipeline.stages.guard_arbiter_decision", lambda d, c, f: (d, []))
    monkeypatch.setattr("pipeline.stages.record_run", lambda m: None)


class TestAsyncAllowAsUnknownOnly:

    @pytest.mark.asyncio
    async def test_rewrite_failing_verification_is_not_passed(self, monkeypatch: pytest.MonkeyPatch):
        from pipeline.stages import stage_arbiter

        calls: dict = {}
        _patch_async_arbiter(monkeypatch, GPT2ResponseSchema.model_validate_json(_VERIFIER_FAIL), calls)

        updates = await stage_arbiter(_arbiter_state())

        resp = updates["early_return"]
        assert calls.get("verifier") == 1
        assert resp.arbiter_decision == "ALLOW_AS_UNKNOWN_ONLY"
        assert resp.rewrite_verdict == "FAIL"
        assert resp.final_verdict == "FAIL"

    @pytest.mark.asyncio
    async def test_rewrite_passing_verification_passes(self, monkeypatch: pytest.MonkeyPatch):
        from pipeline.stages import stage_arbiter

        calls: dict = {}
        _patch_async_arbiter(monkeypatch, GPT2ResponseSchema.model_validate_json(_VERIFIER_PASS), calls)

        updates = await stage_arbiter(_arbiter_state())

        resp = updates["early_return"]
        assert calls.get("verifier") == 1
        assert resp.rewrite_verdict == "PASS"
        assert resp.rewrite_gpt2_raw != "(arbiter-trusted)"
        assert resp.final_verdict == "PASS"
