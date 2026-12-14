"""Public config GET routes must not return any characters of an API key.

GET /api/openai/config and GET /api/tavily/config need no token. They used
to return a key preview (the OpenAI key's last four characters; the Tavily
key's first eight and last four), which narrows and identifies the key.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import config
from api.ui import UI_HTML
from app import app

client = TestClient(app, raise_server_exceptions=False)

# Fake keys built from distinctive runs so any leaked fragment is easy to spot.
OPENAI_KEY = "sk-" + "Q7rW" * 8 + "Zx9K"
TAVILY_KEY = "tvly-" + "Mn4P" * 8 + "Ty2J"


def _fragments(key: str, size: int = 4) -> set[str]:
    return {key[i:i + size] for i in range(len(key) - size + 1)} - {"sk-Q", "tvly"}


@pytest.fixture
def keys_set(monkeypatch):
    monkeypatch.setattr(config, "get_api_key", lambda: OPENAI_KEY)
    monkeypatch.setattr(config, "get_model", lambda: "test-model")
    monkeypatch.setattr(config, "get_tavily_key", lambda: TAVILY_KEY)
    monkeypatch.setattr(config, "is_tavily_enabled", lambda: True)


def test_openai_config_reports_only_key_set_and_model(keys_set):
    response = client.get("/api/openai/config")
    assert response.status_code == 200
    assert response.json() == {"key_set": True, "model": "test-model"}
    assert not any(f in response.text for f in _fragments(OPENAI_KEY))


def test_tavily_config_reports_only_key_set_and_enabled(keys_set):
    response = client.get("/api/tavily/config")
    assert response.status_code == 200
    assert response.json() == {"key_set": True, "enabled": True}
    assert not any(f in response.text for f in _fragments(TAVILY_KEY))


def test_routes_without_keys_are_unchanged(monkeypatch):
    monkeypatch.setattr(config, "get_api_key", lambda: "")
    monkeypatch.setattr(config, "get_tavily_key", lambda: "")
    assert client.get("/api/openai/config").json() == {"key_set": False}
    assert client.get("/api/tavily/config").json() == {"key_set": False, "enabled": False}


def test_ui_status_line_no_longer_reads_a_key_preview():
    assert "key_preview" not in UI_HTML
    assert "'Key set | ' + d.model" in UI_HTML
