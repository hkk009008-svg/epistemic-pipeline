"""Control-plane guard tests: config routes must fail closed without a token.

With no ADMIN_TOKEN (and no KNOWLEDGE_API_TOKEN) the config-mutation routes
used to be open to every caller. They now accept only a direct request from
the machine running the service; everything else needs a bearer token.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import config
from api import routes as routes_mod
from app import app

REMOTE_PEER = ("203.0.113.9", 40000)
LOOPBACK_PEER = ("127.0.0.1", 50000)

STAGE_BODY = {
    "stage": "gpt1",
    "provider": "openai",
    "api_key": "sk-guard-test",
    "model": "guard-test-model",
}

# (path, json body) for every config-mutation route.
CONFIG_ROUTES = [
    ("/api/openai/config", {"api_key": "sk-guard-test", "model": "guard-test-model"}),
    ("/api/tavily/config", {"api_key": "tvly-guard-test", "enabled": True}),
    ("/api/tavily/toggle?enabled=false", None),
    ("/api/stage/config", STAGE_BODY),
    ("/v2/admin/config", STAGE_BODY),
]


def _client(peer: tuple[str, int], base_url: str = "http://localhost:8000") -> TestClient:
    return TestClient(app, raise_server_exceptions=False, base_url=base_url, client=peer)


@pytest.fixture(autouse=True)
def isolated_config(monkeypatch):
    """Start every test with no tokens and throw-away runtime config."""
    monkeypatch.setattr(config, "ADMIN_TOKEN", "")
    monkeypatch.setattr(config, "KNOWLEDGE_API_TOKEN", "")
    monkeypatch.setattr(config, "_runtime", {})
    monkeypatch.setattr(config, "_tavily_runtime", {})
    monkeypatch.setattr(config, "_stage_configs", {})


class TestNoTokenFailsClosed:
    @pytest.mark.parametrize("path,body", CONFIG_ROUTES)
    def test_remote_caller_is_refused_on_every_config_route(self, path, body):
        r = _client(REMOTE_PEER).post(path, json=body)
        assert r.status_code == 403
        detail = r.json()["detail"]
        assert "ADMIN_TOKEN" in detail
        assert "Authorization: Bearer" in detail

    def test_refused_request_changes_nothing(self):
        before_key = config.get_api_key()
        before_stage = config.get_stage_config("gpt1")
        remote = _client(REMOTE_PEER)
        remote.post("/api/openai/config", json={"api_key": "sk-attacker", "model": "attacker-model"})
        remote.post("/api/stage/config", json={**STAGE_BODY, "base_url": "https://openrouter.ai/api/v1"})
        assert config.get_api_key() == before_key
        assert config.get_stage_config("gpt1") == before_stage

    def test_default_test_client_peer_is_not_local(self):
        # Starlette's default peer name is the non-IP string "testclient".
        r = TestClient(app, raise_server_exceptions=False).post("/api/stage/config", json=STAGE_BODY)
        assert r.status_code == 403

    @pytest.mark.parametrize("path,body", CONFIG_ROUTES)
    def test_direct_loopback_caller_is_still_allowed(self, path, body):
        r = _client(LOOPBACK_PEER).post(path, json=body)
        # /api/tavily/toggle answers 400 until a key exists; it must not be 401/403.
        assert r.status_code in (200, 400)
        assert r.status_code == 200 or "Tavily" in r.json()["detail"]

    def test_loopback_change_is_applied(self):
        r = _client(LOOPBACK_PEER).post("/api/stage/config", json=STAGE_BODY)
        assert r.status_code == 200
        assert config.get_stage_config("gpt1")["model"] == "guard-test-model"

    def test_ipv6_loopback_caller_is_allowed(self):
        r = _client(("::1", 50000), base_url="http://[::1]:8000").post("/api/stage/config", json=STAGE_BODY)
        assert r.status_code == 200

    def test_browser_same_origin_post_is_allowed(self):
        r = _client(LOOPBACK_PEER).post(
            "/api/stage/config", json=STAGE_BODY, headers={"Origin": "http://localhost:8000"}
        )
        assert r.status_code == 200


class TestLoopbackIsNotTrustedWhenRelayed:
    @pytest.mark.parametrize("header,value", [
        ("X-Forwarded-For", "127.0.0.1"),
        ("X-Forwarded-For", "203.0.113.9"),
        ("Forwarded", "for=127.0.0.1"),
        ("X-Real-IP", "127.0.0.1"),
        ("X-Forwarded-Host", "localhost"),
        ("X-Forwarded-Proto", "https"),
        ("Via", "1.1 proxy"),
        ("CF-Connecting-IP", "127.0.0.1"),
        ("True-Client-IP", "127.0.0.1"),
    ])
    def test_forwarding_header_disables_the_local_exemption(self, header, value):
        r = _client(LOOPBACK_PEER).post("/api/stage/config", json=STAGE_BODY, headers={header: value})
        assert r.status_code == 403
        assert config.get_stage_config("gpt1")["model"] != "guard-test-model"

    def test_spoofed_forwarded_for_cannot_make_a_remote_caller_local(self):
        r = _client(REMOTE_PEER).post(
            "/api/stage/config", json=STAGE_BODY, headers={"X-Forwarded-For": "127.0.0.1"}
        )
        assert r.status_code == 403

    def test_foreign_host_header_is_refused(self):
        # DNS rebinding: a public name that resolves to 127.0.0.1.
        r = _client(LOOPBACK_PEER, base_url="http://rebind.example.com:8000").post(
            "/api/stage/config", json=STAGE_BODY
        )
        assert r.status_code == 403

    @pytest.mark.parametrize("origin", ["https://evil.example.com", "null"])
    def test_cross_site_origin_is_refused(self, origin):
        r = _client(LOOPBACK_PEER).post(
            "/api/tavily/toggle?enabled=false", headers={"Origin": origin}
        )
        assert r.status_code == 403


class TestTokenConfigured:
    def test_loopback_caller_needs_the_token_once_one_is_set(self, monkeypatch):
        monkeypatch.setattr(config, "ADMIN_TOKEN", "admin-secret")
        r = _client(LOOPBACK_PEER).post("/api/stage/config", json=STAGE_BODY)
        assert r.status_code == 401

    def test_remote_caller_with_valid_token_is_allowed(self, monkeypatch):
        monkeypatch.setattr(config, "ADMIN_TOKEN", "admin-secret")
        r = _client(REMOTE_PEER).post(
            "/api/stage/config", json=STAGE_BODY, headers={"Authorization": "Bearer admin-secret"}
        )
        assert r.status_code == 200

    def test_remote_caller_with_wrong_token_is_refused(self, monkeypatch):
        monkeypatch.setattr(config, "ADMIN_TOKEN", "admin-secret")
        r = _client(REMOTE_PEER).post(
            "/api/stage/config", json=STAGE_BODY, headers={"Authorization": "Bearer wrong"}
        )
        assert r.status_code == 401

    def test_knowledge_token_still_closes_the_control_plane(self, monkeypatch):
        monkeypatch.setattr(config, "KNOWLEDGE_API_TOKEN", "knowledge-secret")
        assert _client(LOOPBACK_PEER).post("/api/stage/config", json=STAGE_BODY).status_code == 401
        r = _client(REMOTE_PEER).post(
            "/api/stage/config", json=STAGE_BODY, headers={"Authorization": "Bearer knowledge-secret"}
        )
        assert r.status_code == 200


class TestLoopbackHelpers:
    @pytest.mark.parametrize("host", ["127.0.0.1", "127.8.9.10", "::1", "::ffff:127.0.0.1"])
    def test_loopback_addresses(self, host):
        assert routes_mod._is_loopback_ip(host) is True

    @pytest.mark.parametrize("host", [
        None, "", "localhost", "testclient", "10.0.0.5", "192.168.1.20", "203.0.113.9",
        "::ffff:10.0.0.5", "2001:db8::1", "127.0.0.1.example.com", "0.0.0.0",
    ])
    def test_non_loopback_addresses(self, host):
        assert routes_mod._is_loopback_ip(host) is False

    @pytest.mark.parametrize("name,expected", [
        ("localhost", True), ("LOCALHOST", True), ("127.0.0.1", True), ("::1", True),
        ("localhost.example.com", False), ("evil.localhost", False), ("", False), (None, False),
    ])
    def test_local_names(self, name, expected):
        assert routes_mod._is_local_name(name) is expected


class TestUiSurfacesRefusals:
    def test_config_forms_show_the_server_refusal_message(self):
        from api.ui import UI_HTML

        assert "async function cfgRefused(r, statusId)" in UI_HTML
        assert "cfgRefused(r, 'ks')" in UI_HTML  # OpenAI key form
        assert UI_HTML.count("cfgRefused(r, 'ts')") == 2  # Tavily key form + toggle
