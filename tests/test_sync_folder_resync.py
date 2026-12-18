"""Re-syncing a folder: edited files, renamed folders and awkward file names.

KnowledgeStore.sync_folder used to fail as soon as a previously synced file
had been edited (it upserted without the current revision), and it aborted
half-way on a sub-folder whose name contains a space, leaving a partly
synced corpus behind.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pipeline.knowledge_store import KnowledgeStore, KnowledgeStoreError


@pytest.fixture(autouse=True)
def no_ingest_root(monkeypatch):
    monkeypatch.delenv("KNOWLEDGE_INGEST_ROOT", raising=False)


@pytest.fixture
def store(tmp_path) -> KnowledgeStore:
    return KnowledgeStore(tmp_path / "knowledge")


@pytest.fixture
def docs(tmp_path) -> Path:
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "alpha.md").write_text("Alpha original wording.", encoding="utf-8")
    (folder / "beta.md").write_text("Beta stays the same.", encoding="utf-8")
    return folder


def _by_id(records) -> dict:
    return {record.document_id: record for record in records}


def _retrieved_text(store: KnowledgeStore, query: str) -> str:
    return " ".join(item.text for item in store.retrieve(query).items)


class TestEditedFiles:
    def test_resync_after_an_edit_creates_a_content_update(self, store, docs):
        first = _by_id(store.sync_folder(docs, target_folder="guides"))
        (docs / "alpha.md").write_text("Alpha revised wording.", encoding="utf-8")

        second = _by_id(store.sync_folder(docs, target_folder="guides"))

        alpha = second["alpha_md"]
        assert alpha.revision_reason == "content_update"
        assert alpha.supersedes_revision_id == first["alpha_md"].revision_id
        assert alpha.revision_id != first["alpha_md"].revision_id
        assert second["beta_md"].revision_id == first["beta_md"].revision_id
        assert "revised" in _retrieved_text(store, "alpha wording")
        assert "original" not in _retrieved_text(store, "alpha wording")

    def test_unchanged_resync_is_idempotent(self, store, docs):
        first = _by_id(store.sync_folder(docs, target_folder="guides"))
        second = _by_id(store.sync_folder(docs, target_folder="guides"))
        assert {k: v.revision_id for k, v in first.items()} == {k: v.revision_id for k, v in second.items()}
        assert all(r.revision_reason == "initial_create" for r in second.values())

    def test_repeated_edits_keep_a_linear_history(self, store, docs):
        revisions = [_by_id(store.sync_folder(docs, target_folder="guides"))["alpha_md"]]
        for n in range(3):
            (docs / "alpha.md").write_text(f"Alpha edit number {n}.", encoding="utf-8")
            revisions.append(_by_id(store.sync_folder(docs, target_folder="guides"))["alpha_md"])
        for older, newer in zip(revisions, revisions[1:]):
            assert newer.supersedes_revision_id == older.revision_id

    def test_resync_into_another_target_is_refused_before_writing(self, store, docs):
        first = _by_id(store.sync_folder(docs, target_folder="guides"))
        with pytest.raises(KnowledgeStoreError, match="outside target folder 'manuals'"):
            store.sync_folder(docs, target_folder="manuals")
        listed = _by_id(store.list_documents())
        assert {k: v.revision_id for k, v in listed.items()} == {
            k: v.revision_id for k, v in first.items()
        }

    def test_sync_does_not_overwrite_a_document_outside_the_target_folder(self, store, docs):
        manual = store.upsert_document("alpha_md", "personal", "Alpha", "Hand-written note.")
        with pytest.raises(KnowledgeStoreError, match="outside target folder"):
            store.sync_folder(docs, target_folder="guides")
        listed = _by_id(store.list_documents())
        assert listed["alpha_md"].revision_id == manual.revision_id
        assert "beta_md" not in listed  # refused before anything was written


class TestAwkwardNames:
    def test_subfolder_with_spaces_is_synced(self, store, docs):
        (docs / "my notes").mkdir()
        (docs / "my notes" / "first idea.md").write_text("A note inside a spaced folder.", encoding="utf-8")

        records = _by_id(store.sync_folder(docs, target_folder="guides"))

        note = records["my_notes_first_idea_md"]
        assert note.folder == "guides/my_notes"
        assert note.title == "First Idea"
        assert "spaced folder" in _retrieved_text(store, "spaced folder")

    def test_resync_with_spaces_after_edit(self, store, docs):
        (docs / "my notes").mkdir()
        target = docs / "my notes" / "first idea.md"
        target.write_text("Spaced note version one.", encoding="utf-8")
        store.sync_folder(docs, target_folder="guides")
        target.write_text("Spaced note version two.", encoding="utf-8")
        records = _by_id(store.sync_folder(docs, target_folder="guides"))
        assert records["my_notes_first_idea_md"].revision_reason == "content_update"

    def test_leading_space_and_long_names_get_valid_stable_ids(self, store, docs):
        long_name = "a very long descriptive meeting note title that keeps going on.md"
        (docs / " leading space.md").write_text("Leading space content.", encoding="utf-8")
        (docs / long_name).write_text("Long name content.", encoding="utf-8")

        first = {r.title: r for r in store.sync_folder(docs, target_folder="guides")}
        second = {r.title: r for r in store.sync_folder(docs, target_folder="guides")}

        for title in ("Leading Space", "A Very Long Descriptive Meeting Note Title That Keeps Going On"):
            assert len(first[title].document_id) <= 64
            assert first[title].document_id[0].isalnum()
            assert second[title].document_id == first[title].document_id
            assert second[title].revision_id == first[title].revision_id

    def test_names_that_collide_are_refused_before_writing(self, store, docs):
        (docs / "a b.md").write_text("Apples.", encoding="utf-8")
        (docs / "a_b.md").write_text("Bananas.", encoding="utf-8")

        with pytest.raises(KnowledgeStoreError, match="a_b_md"):
            store.sync_folder(docs, target_folder="guides")

        assert store.list_documents() == []

    def test_invalid_file_aborts_before_anything_is_written(self, store, docs):
        deep = docs.joinpath(*[f"level {n}" for n in range(9)])
        deep.mkdir(parents=True)
        (deep / "too deep.md").write_text("Nested beyond the folder depth limit.", encoding="utf-8")

        with pytest.raises(ValueError):
            store.sync_folder(docs, target_folder="guides")

        assert store.list_documents() == []

    def test_plain_names_keep_their_previous_ids(self, store, docs):
        (docs / "sub_dir").mkdir()
        (docs / "sub_dir" / "Guide-1.txt").write_text("Plain name.", encoding="utf-8")
        records = _by_id(store.sync_folder(docs, target_folder="guides"))
        assert set(records) == {"alpha_md", "beta_md", "sub_dir_Guide-1_txt"}
        assert records["sub_dir_Guide-1_txt"].folder == "guides/sub_dir"


class TestDeletedFiles:
    def test_default_sync_keeps_documents_whose_file_is_gone(self, store, docs):
        store.sync_folder(docs, target_folder="guides")
        (docs / "alpha.md").unlink()
        store.sync_folder(docs, target_folder="guides")
        assert set(_by_id(store.list_documents())) == {"alpha_md", "beta_md"}

    def test_prune_retires_documents_whose_file_is_gone(self, store, docs):
        store.sync_folder(docs, target_folder="guides")
        revision_before = store.list_documents()[0].corpus_revision
        (docs / "alpha.md").unlink()

        records = _by_id(store.sync_folder(docs, target_folder="guides", prune=True))

        assert set(records) == {"beta_md"}
        listed = store.list_documents()
        assert [r.document_id for r in listed] == ["beta_md"]
        assert listed[0].corpus_revision != revision_before
        assert "Alpha" not in _retrieved_text(store, "alpha wording")

    def test_prune_covers_subfolders_and_leaves_other_folders_alone(self, store, docs):
        (docs / "sub").mkdir()
        (docs / "sub" / "gone.md").write_text("Soon removed.", encoding="utf-8")
        store.sync_folder(docs, target_folder="guides")
        store.upsert_document("other_note", "personal", "Other", "Kept outside the target.")
        store.upsert_document("guidesish", "guides-old", "Near", "Similar folder name.")
        (docs / "sub" / "gone.md").unlink()

        store.sync_folder(docs, target_folder="guides", prune=True)

        assert set(_by_id(store.list_documents())) == {
            "alpha_md", "beta_md", "other_note", "guidesish",
        }

    def test_prune_keeps_files_that_could_not_be_read(self, store, docs):
        store.sync_folder(docs, target_folder="guides")
        (docs / "alpha.md").write_bytes(b"\xff\xfe not utf-8 \xff")
        store.sync_folder(docs, target_folder="guides", prune=True)
        assert "alpha_md" in _by_id(store.list_documents())

    def test_retired_file_can_come_back(self, store, docs):
        original = _by_id(store.sync_folder(docs, target_folder="guides"))["alpha_md"]
        saved = (docs / "alpha.md").read_bytes()
        (docs / "alpha.md").unlink()
        store.sync_folder(docs, target_folder="guides", prune=True)
        (docs / "alpha.md").write_bytes(saved)

        back = _by_id(store.sync_folder(docs, target_folder="guides", prune=True))["alpha_md"]

        assert back.revision_reason == "initial_create"
        assert back.supersedes_revision_id == original.revision_id
        assert back.revision_id != original.revision_id
        assert "original" in _retrieved_text(store, "alpha wording")

    def test_prune_does_nothing_when_the_sync_is_refused(self, store, docs):
        store.sync_folder(docs, target_folder="guides")
        (docs / "alpha.md").unlink()
        (docs / "a b.md").write_text("Apples.", encoding="utf-8")
        (docs / "a_b.md").write_text("Bananas.", encoding="utf-8")
        with pytest.raises(KnowledgeStoreError):
            store.sync_folder(docs, target_folder="guides", prune=True)
        assert set(_by_id(store.list_documents())) == {"alpha_md", "beta_md"}


class TestRoute:
    @pytest.fixture
    def client(self, monkeypatch, tmp_path, docs):
        from collections import defaultdict

        from fastapi.testclient import TestClient

        import config
        from api import rate_limit
        from app import app

        monkeypatch.setattr(config, "KNOWLEDGE_API_TOKEN", "resync-test-secret")
        monkeypatch.setattr(config, "KNOWLEDGE_ROOT", str(tmp_path / "knowledge"))
        monkeypatch.setenv("KNOWLEDGE_INGEST_ROOT", str(docs.parent))
        monkeypatch.setattr(rate_limit, "_requests", defaultdict(list))
        return TestClient(app, raise_server_exceptions=False)

    def _sync(self, client, docs, **extra):
        return client.post(
            "/api/grounded/sync-folder",
            headers={"Authorization": "Bearer resync-test-secret"},
            json={"folder_path": str(docs), "target_folder": "guides", **extra},
        )

    def test_route_resyncs_edits_and_prunes_on_request(self, client, docs):
        assert self._sync(client, docs).status_code == 200
        (docs / "alpha.md").write_text("Alpha revised wording.", encoding="utf-8")
        (docs / "beta.md").unlink()
        (docs / "my notes").mkdir()
        (docs / "my notes" / "new idea.md").write_text("Fresh idea.", encoding="utf-8")

        kept = self._sync(client, docs)
        assert kept.status_code == 200, kept.text
        assert {d["document_id"]: d["revision_reason"] for d in kept.json()} == {
            "alpha_md": "content_update",
            "my_notes_new_idea_md": "initial_create",
        }

        pruned = self._sync(client, docs, prune=True)
        assert pruned.status_code == 200, pruned.text
        listed = client.get(
            "/api/grounded/documents",
            headers={"Authorization": "Bearer resync-test-secret"},
        )
        assert sorted(d["document_id"] for d in listed.json()) == [
            "alpha_md", "my_notes_new_idea_md",
        ]

    def test_route_reports_a_name_clash_as_400(self, client, docs):
        (docs / "a b.md").write_text("Apples.", encoding="utf-8")
        (docs / "a_b.md").write_text("Bananas.", encoding="utf-8")
        response = self._sync(client, docs)
        assert response.status_code == 400
        assert "rename one of them" in response.json()["detail"]

    def test_route_rejects_a_non_boolean_prune(self, client, docs):
        assert self._sync(client, docs, prune="sometimes").status_code == 422
