"""Integration tests for API routes using FastAPI TestClient.

Tests API endpoints, middleware, rate limiting, error handling,
and security headers without making any LLM calls.
"""
from __future__ import annotations

from collections import defaultdict

import pytest
from fastapi.testclient import TestClient

import config
from api import rate_limit
from app import app

# These tests act as the operator on the machine running the service: with no
# ADMIN_TOKEN set, config routes accept only a direct loopback caller (remote
# callers are covered in tests/test_admin_guard.py).
client = TestClient(
    app,
    raise_server_exceptions=False,
    base_url="http://localhost:8000",
    client=("127.0.0.1", 50000),
)


@pytest.fixture(autouse=True)
def _fresh_rate_limit_window(monkeypatch):
    """Give each test its own limiter state.

    The limiter no longer trusts X-Forwarded-For by default (TRUSTED_PROXY_DEPTH=0),
    so the per-test X-Forwarded-For values below no longer give separate buckets.
    """
    monkeypatch.setattr(rate_limit, "_requests", defaultdict(list))


# ===================================================================
# Health endpoint
# ===================================================================

class TestHealth:
    def test_health_returns_ok(self):
        r = client.get("/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"


# ===================================================================
# UI endpoint
# ===================================================================

class TestUI:
    def test_root_returns_html(self):
        r = client.get("/")
        assert r.status_code == 200
        assert "text/html" in r.headers["content-type"]
        assert "Epistemic" in r.text


# ===================================================================
# Security headers
# ===================================================================

class TestSecurityHeaders:
    def test_security_headers_present(self):
        r = client.get("/health")
        assert r.headers.get("x-content-type-options") == "nosniff"
        assert r.headers.get("x-frame-options") == "DENY"
        assert r.headers.get("x-xss-protection") == "1; mode=block"
        assert r.headers.get("referrer-policy") == "strict-origin-when-cross-origin"


# ===================================================================
# Rate limit info endpoint
# ===================================================================

class TestRateLimit:
    def test_rate_limit_returns_info(self):
        r = client.get("/api/rate-limit")
        assert r.status_code == 200
        data = r.json()
        assert "limit" in data
        assert "remaining" in data
        assert "used" in data
        assert data["limit"] > 0

    def test_rate_limit_remaining_is_bounded(self):
        r = client.get("/api/rate-limit")
        data = r.json()
        assert 0 <= data["remaining"] <= data["limit"]

    def test_x_forwarded_for_extraction(self):
        r = client.get("/api/rate-limit", headers={"x-forwarded-for": "10.0.0.1, 10.0.0.2"})
        assert r.status_code == 200
        data = r.json()
        assert "limit" in data


# ===================================================================
# OpenAI config endpoints
# ===================================================================

class TestOpenAIConfig:
    def test_get_config_no_key(self):
        r = client.get("/api/openai/config")
        assert r.status_code == 200
        data = r.json()
        # In test env, key may or may not be set
        assert "key_set" in data

    def test_set_config_empty_key_rejected(self):
        r = client.post("/api/openai/config", json={"api_key": "", "model": "gpt-4o-mini"})
        assert r.status_code == 400

    def test_set_config_whitespace_key_rejected(self):
        r = client.post("/api/openai/config", json={"api_key": "   ", "model": "gpt-4o-mini"})
        assert r.status_code == 400


# ===================================================================
# Tavily config endpoints
# ===================================================================

class TestTavilyConfig:
    def test_get_tavily_config(self):
        r = client.get("/api/tavily/config")
        assert r.status_code == 200
        data = r.json()
        assert "key_set" in data

    def test_toggle_without_key_fails(self):
        r = client.post("/api/tavily/toggle?enabled=true")
        # May fail if no key set
        assert r.status_code in (200, 400)


# ===================================================================
# Pipeline endpoint - error cases (no LLM calls)
# ===================================================================

class TestPipelineErrors:
    def test_missing_api_key(self):
        """Pipeline should fail gracefully when no API key is set."""
        # This depends on test env state, but should not crash
        r = client.post("/api/pipeline", json={"prompt": "test"})
        assert r.status_code in (200, 400, 429)

    def test_empty_prompt_rejected(self):
        """Empty prompt should be rejected by Pydantic validation."""
        r = client.post("/api/pipeline", json={})
        assert r.status_code == 422  # Pydantic validation error

    def test_prompt_too_long_rejected(self):
        """Prompt exceeding MAX_PROMPT_LENGTH should be rejected."""
        r = client.post("/api/pipeline", json={"prompt": "x" * 10001})
        assert r.status_code == 422


# ===================================================================
# Feedback endpoint
# ===================================================================

class TestFeedback:
    def test_submit_valid_feedback(self):
        r = client.post("/api/feedback", json={
            "rating": "accurate",
            "prompt": "test prompt",
        })
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert "feedback_id" in data

    def test_invalid_rating_rejected(self):
        r = client.post("/api/feedback", json={
            "rating": "invalid_value",
            "prompt": "test",
        })
        assert r.status_code == 400

    def test_feedback_summary(self):
        r = client.get("/api/feedback/summary")
        assert r.status_code == 200
        data = r.json()
        assert "total_feedback" in data


# ===================================================================
# Metrics endpoint
# ===================================================================

class TestMetrics:
    def test_metrics_returns_data(self):
        r = client.get("/api/metrics")
        assert r.status_code == 200
        data = r.json()
        assert "total_requests" in data


# ===================================================================
# Stage config endpoints
# ===================================================================

class TestStageConfig:
    def test_get_stage_config(self):
        for stage in ("gpt1", "gpt2", "gpt3"):
            r = client.get(f"/api/stage/config/{stage}")
            assert r.status_code == 200
            data = r.json()
            assert data["stage"] == stage
            assert "provider" in data

    def test_get_unknown_stage_404(self):
        r = client.get("/api/stage/config/gpt4")
        assert r.status_code == 404

    def test_set_invalid_stage_rejected(self):
        r = client.post("/api/stage/config", json={
            "stage": "gpt4",
            "provider": "openai",
            "api_key": "sk-test123",
            "model": "gpt-4o-mini",
        })
        assert r.status_code == 422

    def test_set_stage_config(self):
        r = client.post("/api/stage/config", json={
            "stage": "gpt1",
            "provider": "openai",
            "api_key": "sk-test123",
            "model": "gpt-4o-mini",
        })
        assert r.status_code == 200


# ===================================================================
# NLI status endpoint
# ===================================================================

class TestNLIStatus:
    def test_nli_status_returns_structure(self):
        r = client.get("/api/nli/status")
        assert r.status_code == 200
        data = r.json()
        assert "available" in data
        assert "mode" in data
        assert "thresholds" in data
        assert "entailment" in data["thresholds"]

    def test_health_includes_nli(self):
        r = client.get("/health")
        data = r.json()
        assert "nli_available" in data
        assert "nli_mode" in data


# ===================================================================
# V2 pipeline endpoint
# ===================================================================

class TestV2Pipeline:
    def test_v2_pipeline_validation(self):
        """V2 pipeline rejects empty prompt same as v1."""
        r = client.post("/v2/pipeline", json={})
        assert r.status_code == 422

    def test_v2_pipeline_exists(self):
        """V2 pipeline is reachable and returns error (no API key)."""
        r = client.post("/v2/pipeline", json={"prompt": "test"})
        assert r.status_code in (200, 400, 429)


# ===================================================================
# V2 admin and public capabilities
# ===================================================================

class TestV2Admin:
    def test_v2_admin_config_accepted_no_auth(self):
        """Without ADMIN_TOKEN set, admin endpoints are open to a local caller only."""
        r = client.post("/v2/admin/config", json={
            "stage": "gpt1",
            "provider": "openai",
            "api_key": "sk-test",
            "model": "gpt-4o",
        })
        assert r.status_code == 200

    def test_v2_admin_rejects_bad_base_url(self):
        """base_url not in allowlist should be rejected."""
        r = client.post("/v2/admin/config", json={
            "stage": "gpt1",
            "provider": "ollama",
            "api_key": "ollama",
            "model": "llama3",
            "base_url": "http://evil.example.com/v1",
        })
        assert r.status_code == 400

    def test_v2_admin_allows_localhost_base_url(self):
        """Localhost base_url should be allowed."""
        r = client.post("/v2/admin/config", json={
            "stage": "gpt1",
            "provider": "ollama",
            "api_key": "ollama",
            "model": "llama3",
            "base_url": "http://localhost:11434/v1",
        })
        assert r.status_code == 200


class TestV2PublicCapabilities:
    def test_capabilities_returns_structure(self):
        r = client.get("/v2/public/capabilities")
        assert r.status_code == 200
        data = r.json()
        assert "providers" in data
        assert "stages" in data
        assert "tiers" in data
        assert "nli_available" in data
        assert "tavily_enabled" in data


# ===================================================================
# Stage config base_url validation
# ===================================================================

class TestBaseUrlValidation:
    def test_stage_config_rejects_bad_base_url(self):
        """base_url not in allowlist should be rejected."""
        r = client.post("/api/stage/config", json={
            "stage": "gpt1",
            "provider": "ollama",
            "api_key": "ollama",
            "model": "llama3",
            "base_url": "http://internal-server.local/v1",
        })
        assert r.status_code == 400

    def test_stage_config_accepts_openrouter_url(self):
        r = client.post("/api/stage/config", json={
            "stage": "gpt1",
            "provider": "openrouter",
            "api_key": "or-test",
            "model": "mix",
            "base_url": "https://openrouter.ai/api/v1",
        })
        assert r.status_code == 200


# ===================================================================
# Stress endpoint - validation only
# ===================================================================

class TestStressValidation:
    def test_stress_no_key(self):
        """Stress should fail gracefully without API key."""
        r = client.post("/api/stress", json={})
        assert r.status_code in (200, 400, 429)


# ===================================================================
# Regression: SSRF prevention via URL authority bypass
# ===================================================================

class TestSSRFPrevention:
    """Verify that URL authority/userinfo bypass attacks are blocked."""

    def test_ssrf_authority_bypass_rejected(self):
        """http://localhost:password@attacker.com must be rejected.

        Regression: old prefix-based check saw 'http://localhost:' and allowed it,
        but the actual HTTP request would go to attacker.com.
        """
        r = client.post("/api/stage/config", json={
            "stage": "gpt1",
            "provider": "ollama",
            "api_key": "test",
            "model": "llama3",
            "base_url": "http://localhost:password@attacker.com/v1",
        })
        assert r.status_code == 400

    def test_ssrf_evil_subdomain_of_localhost_rejected(self):
        """evil.localhost should be rejected (DNS rebinding risk)."""
        r = client.post("/api/stage/config", json={
            "stage": "gpt1",
            "provider": "ollama",
            "api_key": "test",
            "model": "llama3",
            "base_url": "http://evil.localhost:11434/v1",
        })
        assert r.status_code == 400

    def test_valid_subdomain_of_allowed_host_accepted(self):
        """staging.api.openai.com should be accepted via subdomain matching."""
        r = client.post("/api/stage/config", json={
            "stage": "gpt1",
            "provider": "openai",
            "api_key": "sk-test",
            "model": "gpt-4o",
            "base_url": "https://staging.api.openai.com/v1",
        })
        assert r.status_code == 200

    def test_http_external_host_rejected(self):
        """Non-HTTPS external base_url should be rejected."""
        r = client.post("/api/stage/config", json={
            "stage": "gpt1",
            "provider": "openai",
            "api_key": "sk-test",
            "model": "gpt-4o",
            "base_url": "http://api.openai.com/v1",
        })
        assert r.status_code == 400

    def test_localhost_http_allowed(self):
        """Localhost can use HTTP (local dev)."""
        r = client.post("/api/stage/config", json={
            "stage": "gpt1",
            "provider": "ollama",
            "api_key": "ollama",
            "model": "llama3",
            "base_url": "http://localhost:11434/v1",
        })
        assert r.status_code == 200

    def test_127_0_0_1_http_allowed(self):
        """127.0.0.1 can use HTTP (local dev)."""
        r = client.post("/api/stage/config", json={
            "stage": "gpt1",
            "provider": "ollama",
            "api_key": "ollama",
            "model": "llama3",
            "base_url": "http://127.0.0.1:11434/v1",
        })
        assert r.status_code == 200


# ===================================================================
# Regression: IP extraction for rate limiting
# ===================================================================

class TestIPExtraction:
    """Verify IP extraction uses rightmost X-Forwarded-For entry."""

    def test_rate_limit_uses_rightmost_ip(self):
        """Rate limit info should use the proxy-appended (rightmost) IP."""
        r = client.get(
            "/api/rate-limit",
            headers={"X-Forwarded-For": "spoofed-ip, real-ip"},
        )
        assert r.status_code == 200
        # The response should work without error — we can't directly
        # verify which IP was used, but the endpoint must not crash

    def test_rate_limit_single_forwarded_ip(self):
        """Single X-Forwarded-For entry should be used as-is."""
        r = client.get(
            "/api/rate-limit",
            headers={"X-Forwarded-For": "1.2.3.4"},
        )
        assert r.status_code == 200


# ===================================================================
# Grounded Knowledge Corpus Endpoints
# ===================================================================

class TestGroundedEndpoints:
    """Verify grounded RAG endpoints with auth, document ops, and receipts."""

    def test_grounded_disabled_when_token_unset(self, monkeypatch):
        monkeypatch.setattr(config, "KNOWLEDGE_API_TOKEN", "")
        r = client.get("/api/grounded/documents", headers={"X-Forwarded-For": "10.100.1.1"})
        assert r.status_code == 503
        assert "disabled until KNOWLEDGE_API_TOKEN is set" in r.json()["detail"]

    def test_grounded_unauthorized_with_wrong_token(self, monkeypatch):
        monkeypatch.setattr(config, "KNOWLEDGE_API_TOKEN", "valid-secret")
        r = client.get("/api/grounded/documents", headers={"Authorization": "Bearer wrong-secret", "X-Forwarded-For": "10.100.1.2"})
        assert r.status_code == 401

    def test_grounded_document_crud_and_list(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "KNOWLEDGE_API_TOKEN", "valid-secret")
        monkeypatch.setattr(config, "KNOWLEDGE_ROOT", tmp_path / "knowledge")
        headers = {"Authorization": "Bearer valid-secret", "X-Forwarded-For": "10.100.1.3"}

        # 1. Upsert document
        r = client.post(
            "/api/grounded/documents/doc1",
            json={
                "folder": "test_folder",
                "title": "Test Title",
                "content": "This is sample content for testing grounded knowledge.",
            },
            headers=headers,
        )
        assert r.status_code == 200
        data = r.json()
        assert data["document_id"] == "doc1"
        assert data["title"] == "Test Title"

        # 2. List documents
        r_list = client.get("/api/grounded/documents", headers={"Authorization": "Bearer valid-secret", "X-Forwarded-For": "10.100.1.4"})
        assert r_list.status_code == 200
        docs = r_list.json()
        assert len(docs) == 1
        assert docs[0]["document_id"] == "doc1"

        # 3. List with folder filter
        r_filtered = client.get("/api/grounded/documents?folder=other_folder", headers={"Authorization": "Bearer valid-secret", "X-Forwarded-For": "10.100.1.5"})
        assert r_filtered.status_code == 200
        assert len(r_filtered.json()) == 0

    def test_grounded_sync_folder(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "KNOWLEDGE_API_TOKEN", "valid-secret")
        monkeypatch.setattr(config, "KNOWLEDGE_ROOT", tmp_path / "knowledge")
        headers = {"Authorization": "Bearer valid-secret", "X-Forwarded-For": "10.100.1.6"}

        # Create sample folder with markdown files
        source_dir = tmp_path / "source_docs"
        source_dir.mkdir()
        (source_dir / "guide.md").write_text("Markdown user guide content for sync.", encoding="utf-8")
        (source_dir / "faq.txt").write_text("Frequently asked questions content.", encoding="utf-8")
        # Folder sync is disabled until the operator names an ingest root.
        monkeypatch.setenv("KNOWLEDGE_INGEST_ROOT", str(source_dir))

        r = client.post(
            "/api/grounded/sync-folder",
            json={"folder_path": str(source_dir), "target_folder": "guides"},
            headers=headers,
        )
        assert r.status_code == 200
        synced = r.json()
        assert len(synced) == 2
        titles = {s["title"] for s in synced}
        assert "Guide" in titles
        assert "Faq" in titles

    def test_grounded_receipt_404_when_missing(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "KNOWLEDGE_API_TOKEN", "valid-secret")
        monkeypatch.setattr(config, "KNOWLEDGE_ROOT", tmp_path / "knowledge")
        headers = {"Authorization": "Bearer valid-secret", "X-Forwarded-For": "10.100.1.7"}

        r = client.get("/api/grounded/receipts/nonexistent_run_id", headers=headers)
        assert r.status_code == 404


class TestStreamingSecurityRedaction:
    """Verify streaming endpoints never leak raw internal exception messages."""

    def test_async_streaming_redacts_unhandled_exceptions(self, monkeypatch):
        import json as _json
        import api.routes as routes_mod

        async def boom(req, emit=None):
            raise RuntimeError("sk-secret-internal-key leaked in exception")

        monkeypatch.setattr(routes_mod, "run_pipeline_async", boom)
        r = client.post(
            "/api/pipeline",
            json={"prompt": "test streaming error", "stream": True},
            headers={"X-Forwarded-For": "10.200.1.1"},
        )
        assert r.status_code == 200
        lines = [line for line in r.text.splitlines() if line.strip()]
        assert len(lines) == 1
        payload = _json.loads(lines[0])
        assert payload["type"] == "error"
        assert payload["status_code"] == 500
        assert payload["detail"] == "Internal server error"
        assert "sk-secret" not in r.text
