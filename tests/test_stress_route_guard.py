"""POST /api/stress: operator-only, unspoofable rate limit key, capped body.

Each stress call can start up to 100 full pipelines. It used to be open to
anyone, its rate limit could be dodged with a made-up X-Forwarded-For header,
and its body had no size limit. No LLM is called here: the stress generator
is replaced with a stub.
"""
from __future__ import annotations

import json
from collections import defaultdict

import pytest
from fastapi.testclient import TestClient

import config
from api import rate_limit
from api import routes as routes_mod
from app import app

LOOPBACK_PEER = ("127.0.0.1", 50000)
REMOTE_PEER = ("203.0.113.9", 40000)


def _client(peer: tuple[str, int], base_url: str = "http://localhost:8000") -> TestClient:
    return TestClient(app, raise_server_exceptions=False, base_url=base_url, client=peer)


@pytest.fixture(autouse=True)
def stubbed_stress(monkeypatch):
    calls: list[dict] = []

    def fake_generate(tests, tier="strict", start_index=0):
        calls.append({"count": len(tests), "tier": tier, "start_index": start_index})
        yield json.dumps({"type": "summary", "total_tests": len(tests)}) + "\n"

    monkeypatch.setattr(routes_mod, "generate_stress_results", fake_generate)
    monkeypatch.setattr(config, "has_api_key", lambda: True)
    monkeypatch.setattr(config, "ADMIN_TOKEN", "")
    monkeypatch.setattr(config, "KNOWLEDGE_API_TOKEN", "")
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 3)
    monkeypatch.setattr(rate_limit, "_requests", defaultdict(list))
    monkeypatch.setattr(rate_limit, "_TRUSTED_PROXY_DEPTH", 0)
    return calls


class TestStressNeedsOperatorAccess:
    def test_remote_caller_without_token_is_refused(self, stubbed_stress):
        r = _client(REMOTE_PEER).post("/api/stress", json={"count": 1})
        assert r.status_code == 403
        assert "ADMIN_TOKEN" in r.json()["detail"]
        assert stubbed_stress == []

    def test_direct_local_caller_without_token_can_run_it(self, stubbed_stress):
        r = _client(LOOPBACK_PEER).post("/api/stress", json={"count": 1, "tier": "light"})
        assert r.status_code == 200
        assert json.loads(r.text.splitlines()[-1])["type"] == "summary"
        assert stubbed_stress and stubbed_stress[0]["tier"] == "light"

    def test_spoofed_loopback_forwarded_for_is_refused(self, stubbed_stress):
        r = _client(REMOTE_PEER).post(
            "/api/stress", json={"count": 1}, headers={"X-Forwarded-For": "127.0.0.1"}
        )
        assert r.status_code == 403
        assert stubbed_stress == []

    def test_token_is_required_once_configured(self, monkeypatch, stubbed_stress):
        monkeypatch.setattr(config, "ADMIN_TOKEN", "admin-secret")
        refused = _client(LOOPBACK_PEER).post("/api/stress", json={"count": 1})
        assert refused.status_code == 401
        assert "Authorization: Bearer <ADMIN_TOKEN>" in refused.json()["detail"]
        allowed = _client(REMOTE_PEER).post(
            "/api/stress", json={"count": 1}, headers={"Authorization": "Bearer admin-secret"}
        )
        assert allowed.status_code == 200
        assert len(stubbed_stress) == 1

    def test_refused_callers_do_not_use_up_the_rate_limit(self, stubbed_stress):
        remote = _client(REMOTE_PEER)
        for _ in range(5):
            assert remote.post("/api/stress", json={"count": 1}).status_code == 403
        assert rate_limit._requests.get(REMOTE_PEER[0], []) == []


class TestRateLimitKey:
    def test_forwarded_for_cannot_buy_fresh_quota(self, stubbed_stress):
        local = _client(LOOPBACK_PEER)
        statuses = [
            local.post("/api/pipeline", json={"prompt": "x" * 20_000},
                       headers={"X-Forwarded-For": f"198.51.100.{i}"}).status_code
            for i in range(5)
        ]
        # Limit is 3 per minute for the one real peer, whatever the header says.
        assert statuses[:3] == [422, 422, 422]
        assert statuses[3:] == [429, 429]

    def test_refusal_names_the_proxy_setting_when_forwarded_for_is_ignored(self, stubbed_stress):
        local = _client(LOOPBACK_PEER)
        for _ in range(3):
            local.post("/api/pipeline", json={"prompt": "x" * 20_000})
        r = local.post("/api/pipeline", json={"prompt": "x" * 20_000},
                       headers={"X-Forwarded-For": "198.51.100.7"})
        assert r.status_code == 429
        assert "TRUSTED_PROXY_DEPTH" in r.json()["detail"]

    def test_trusted_proxy_depth_uses_the_proxy_appended_entry(self, monkeypatch, stubbed_stress):
        monkeypatch.setattr(rate_limit, "_TRUSTED_PROXY_DEPTH", 1)
        local = _client(LOOPBACK_PEER)
        # Each request has a different real client (the rightmost, proxy-set entry).
        for i in range(5):
            r = local.post("/api/pipeline", json={"prompt": "x" * 20_000},
                           headers={"X-Forwarded-For": f"10.0.0.1, 198.51.100.{i}"})
            assert r.status_code == 422
        # The client-controlled leftmost entry is not used as the key.
        assert "10.0.0.1" not in rate_limit._requests

    def test_extract_client_ip_defaults_to_the_peer(self, stubbed_stress):
        class _Req:
            headers = {"x-forwarded-for": "198.51.100.1"}

            class client:
                host = "192.0.2.10"

        assert rate_limit._extract_client_ip(_Req()) == "192.0.2.10"


class TestStressBodyCap:
    def test_oversized_declared_body_is_refused(self, stubbed_stress):
        body = json.dumps({"category": "c" * 10_000})
        r = _client(LOOPBACK_PEER).post(
            "/api/stress", content=body, headers={"Content-Type": "application/json"}
        )
        assert r.status_code == 413
        assert stubbed_stress == []

    def test_oversized_streamed_body_without_length_is_refused(self, stubbed_stress):
        def chunks():
            yield b'{"category": "'
            for _ in range(10):
                yield b"c" * 1_000
            yield b'"}'

        r = _client(LOOPBACK_PEER).post(
            "/api/stress", content=chunks(), headers={"Content-Type": "application/json"}
        )
        assert r.status_code == 413
        assert stubbed_stress == []

    def test_normal_body_is_accepted(self, stubbed_stress):
        r = _client(LOOPBACK_PEER).post("/api/stress", json={"count": 2, "start_index": 0})
        assert r.status_code == 200
        assert len(stubbed_stress) == 1

    def test_invalid_body_still_gets_a_validation_error(self, stubbed_stress):
        r = _client(LOOPBACK_PEER).post("/api/stress", json={"count": 0})
        assert r.status_code == 422
