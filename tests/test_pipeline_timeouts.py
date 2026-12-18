"""Timeouts must stop pipeline work, and a failure must not rerun the pipeline.

The pipelines are replaced with stubs that record how far they got; no LLM
is called. Each stub stage stands for one paid LLM call.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from collections import defaultdict

import pytest
from fastapi.testclient import TestClient

from api import rate_limit
from api import routes as routes_mod
from app import app

client = TestClient(app, raise_server_exceptions=False)
STAGES = 40
STAGE_SECONDS = 0.05


@pytest.fixture(autouse=True)
def short_timeout(monkeypatch):
    monkeypatch.setattr(routes_mod, "_PIPELINE_TIMEOUT", 0.3)
    monkeypatch.setattr(rate_limit, "_requests", defaultdict(list))


def _sync_pipeline_stub(progress: dict):
    """Stand-in for run_pipeline: one emit per stage, like the real one."""

    def fake_run_pipeline(req, emit=None):
        progress["started"] = True
        try:
            for stage in range(STAGES):
                if emit is not None:
                    emit({"type": "stage_start", "stage": f"s{stage}"})
                progress["stages"] = stage + 1
                time.sleep(STAGE_SECONDS)
            progress["finished"] = True
        finally:
            progress["done"].set()

    return fake_run_pipeline


def _wait_for_worker(progress: dict) -> None:
    assert progress["done"].wait(STAGES * STAGE_SECONDS + 5), "worker never returned"


class TestV2SyncPipelineStopsAfterTimeout:
    def test_non_streaming_timeout_stops_the_worker(self, monkeypatch):
        progress = {"done": threading.Event(), "stages": 0}
        monkeypatch.setattr(routes_mod, "run_pipeline", _sync_pipeline_stub(progress))

        r = client.post("/v2/pipeline", json={"prompt": "timeout probe"})

        assert r.status_code == 504
        _wait_for_worker(progress)
        assert "finished" not in progress
        assert progress["stages"] < STAGES

    def test_streaming_timeout_stops_the_worker(self, monkeypatch):
        progress = {"done": threading.Event(), "stages": 0}
        monkeypatch.setattr(routes_mod, "run_pipeline", _sync_pipeline_stub(progress))

        r = client.post("/v2/pipeline", json={"prompt": "timeout probe", "stream": True})

        assert r.status_code == 200
        last = json.loads(r.text.strip().splitlines()[-1])
        assert last["type"] == "error" and last["status_code"] == 504
        _wait_for_worker(progress)
        assert "finished" not in progress
        assert progress["stages"] < STAGES

    def test_stage_events_still_stream_before_the_timeout(self, monkeypatch):
        progress = {"done": threading.Event(), "stages": 0}
        monkeypatch.setattr(routes_mod, "run_pipeline", _sync_pipeline_stub(progress))

        r = client.post("/v2/pipeline", json={"prompt": "timeout probe", "stream": True})

        events = [json.loads(line) for line in r.text.strip().splitlines()]
        assert any(e.get("type") == "stage_start" for e in events)
        _wait_for_worker(progress)

    def test_fast_pipeline_is_unaffected(self, monkeypatch):
        sentinel = object()
        seen = {}

        def quick(req, emit=None):
            emit({"type": "stage_start", "stage": "gpt1"})  # must not raise
            seen["ok"] = True
            return sentinel

        monkeypatch.setattr(routes_mod, "run_pipeline", quick)
        monkeypatch.setattr(routes_mod, "_PIPELINE_TIMEOUT", 5)

        async def call():
            return await routes_mod.v2_pipeline_endpoint(
                routes_mod.PipelineRequest(prompt="fast"), request=None
            )

        assert asyncio.run(call()) is sentinel
        assert seen == {"ok": True}


class TestAsyncPipelineEndpoint:
    def test_timeout_cancels_the_async_pipeline(self, monkeypatch):
        state = {"cancelled": False, "finished": False}

        async def slow_pipeline(req, emit=None):
            try:
                await asyncio.sleep(5)
                state["finished"] = True
            except asyncio.CancelledError:
                state["cancelled"] = True
                raise

        monkeypatch.setattr(routes_mod, "run_pipeline_async", slow_pipeline)

        r = client.post("/api/pipeline", json={"prompt": "timeout probe"})

        assert r.status_code == 504
        assert state == {"cancelled": True, "finished": False}

    def test_unexpected_failure_does_not_rerun_the_pipeline(self, monkeypatch):
        sync_calls = []

        async def broken_pipeline(req, emit=None):
            raise RuntimeError("bug after some paid calls")

        def sync_pipeline(req, emit=None):
            sync_calls.append(req)
            raise AssertionError("the sync pipeline must not run as a fallback")

        monkeypatch.setattr(routes_mod, "run_pipeline_async", broken_pipeline)
        monkeypatch.setattr(routes_mod, "run_pipeline", sync_pipeline)

        r = client.post("/api/pipeline", json={"prompt": "failure probe"})

        assert r.status_code == 500
        assert r.json()["detail"] == "Internal server error"
        assert "bug after some paid calls" not in r.text
        assert sync_calls == []

    def test_pipeline_error_keeps_its_status(self, monkeypatch):
        async def refused(req, emit=None):
            raise routes_mod.PipelineError(400, "Set your OpenAI API key first.")

        monkeypatch.setattr(routes_mod, "run_pipeline_async", refused)
        r = client.post("/api/pipeline", json={"prompt": "no key"})
        assert r.status_code == 400
        assert r.json()["detail"] == "Set your OpenAI API key first."


def test_cancellable_emit_forwards_until_cancelled():
    seen = []
    cancelled = threading.Event()
    emit = routes_mod._cancellable_emit(cancelled, seen.append)
    emit({"stage": "a"})
    cancelled.set()
    with pytest.raises(routes_mod._PipelineCancelled):
        emit({"stage": "b"})
    assert seen == [{"stage": "a"}]
