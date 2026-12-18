"""POST /api/grounded/sync-folder must stay inside KNOWLEDGE_INGEST_ROOT.

A holder of the knowledge token used to be able to ingest (and then query)
any directory the server process could read. The route now refuses to run
until the operator names an ingest root, and the resolved real path of the
requested folder has to be inside it.
"""
from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import config
from api import rate_limit
from app import app
from pipeline.knowledge_store import KnowledgeStore

client = TestClient(app, raise_server_exceptions=False)
HEADERS = {"Authorization": "Bearer ingest-test-secret"}
SECRET = "OUTSIDE_SECRET_MARKER"


@pytest.fixture(autouse=True)
def grounded_env(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "KNOWLEDGE_API_TOKEN", "ingest-test-secret")
    monkeypatch.setattr(config, "KNOWLEDGE_ROOT", str(tmp_path / "knowledge"))
    monkeypatch.delenv("KNOWLEDGE_INGEST_ROOT", raising=False)
    # Private limiter state so these requests never share a bucket with other modules.
    monkeypatch.setattr(rate_limit, "_requests", defaultdict(list))


@pytest.fixture
def tree(tmp_path) -> dict[str, Path]:
    """An ingest root with one allowed folder, plus look-alike and outside folders."""
    allowed = tmp_path / "allowed"
    inside = allowed / "team_docs"
    sibling = tmp_path / "allowed_evil"
    outside = tmp_path / "outside"
    for directory in (inside, sibling, outside):
        directory.mkdir(parents=True)
    (inside / "handbook.md").write_text("Approved internal handbook.", encoding="utf-8")
    (sibling / "evil.md").write_text(f"{SECRET} sibling", encoding="utf-8")
    (outside / "secret.txt").write_text(f"{SECRET} outside", encoding="utf-8")
    return {"allowed": allowed, "inside": inside, "sibling": sibling, "outside": outside}


def _sync(folder: Path | str):
    return client.post(
        "/api/grounded/sync-folder",
        headers=HEADERS,
        json={"folder_path": str(folder), "target_folder": "guides"},
    )


def _active_documents() -> list[str]:
    return [record.document_id for record in KnowledgeStore(config.KNOWLEDGE_ROOT).list_documents()]


def _symlink_or_skip(link: Path, target: Path) -> None:
    try:
        os.symlink(target, link, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symbolic links are not available here: {exc}")


@pytest.mark.parametrize("configured", [None, "", "   "])
def test_sync_is_disabled_until_an_ingest_root_is_configured(tree, monkeypatch, configured):
    if configured is not None:
        monkeypatch.setenv("KNOWLEDGE_INGEST_ROOT", configured)
    response = _sync(tree["inside"])
    assert response.status_code == 503
    assert "KNOWLEDGE_INGEST_ROOT" in response.json()["detail"]
    assert _active_documents() == []


def test_folder_inside_the_root_is_ingested(tree, monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_INGEST_ROOT", str(tree["allowed"]))
    response = _sync(tree["inside"])
    assert response.status_code == 200
    assert [doc["document_id"] for doc in response.json()] == ["handbook_md"]


def test_the_root_itself_may_be_synced(tree, monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_INGEST_ROOT", str(tree["allowed"]))
    response = _sync(tree["allowed"])
    assert response.status_code == 200
    assert len(response.json()) == 1


@pytest.mark.parametrize("case", ["outside", "sibling", "traversal", "parent"])
def test_folder_outside_the_root_is_refused(tree, monkeypatch, case):
    monkeypatch.setenv("KNOWLEDGE_INGEST_ROOT", str(tree["allowed"]))
    requested = {
        "outside": tree["outside"],
        # Shares the root's name as a string prefix ("allowed" vs "allowed_evil").
        "sibling": tree["sibling"],
        "traversal": tree["inside"] / ".." / ".." / "outside",
        "parent": tree["allowed"].parent,
    }[case]
    response = _sync(requested)
    assert response.status_code == 400
    assert SECRET not in response.text
    assert _active_documents() == []


def test_symlinked_folder_pointing_outside_is_refused(tree, monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_INGEST_ROOT", str(tree["allowed"]))
    link = tree["allowed"] / "linked_outside"
    _symlink_or_skip(link, tree["outside"])
    response = _sync(link)
    assert response.status_code == 400
    assert _active_documents() == []


def test_path_through_a_symlinked_parent_is_refused(tree, monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_INGEST_ROOT", str(tree["allowed"]))
    (tree["outside"] / "nested").mkdir()
    (tree["outside"] / "nested" / "deep.txt").write_text(f"{SECRET} nested", encoding="utf-8")
    _symlink_or_skip(tree["allowed"] / "bridge", tree["outside"])
    # The last component is a real directory; only its parent is a link.
    response = _sync(tree["allowed"] / "bridge" / "nested")
    assert response.status_code == 400
    assert _active_documents() == []


def test_symlink_inside_an_allowed_folder_is_refused(tree, monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_INGEST_ROOT", str(tree["allowed"]))
    _symlink_or_skip(tree["inside"] / "leak.txt", tree["outside"] / "secret.txt")
    response = _sync(tree["inside"])
    assert response.status_code == 400
    assert _active_documents() == []
    assert KnowledgeStore(config.KNOWLEDGE_ROOT).retrieve(SECRET).items == ()


def test_ingest_root_given_as_a_symlink_is_resolved(tree, monkeypatch, tmp_path):
    alias = tmp_path / "alias_root"
    _symlink_or_skip(alias, tree["allowed"])
    monkeypatch.setenv("KNOWLEDGE_INGEST_ROOT", str(alias))
    assert _sync(tree["inside"]).status_code == 200
    assert _sync(tree["outside"]).status_code == 400
