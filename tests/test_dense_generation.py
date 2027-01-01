"""Synthetic backend only: no Chroma installation or embedding model call."""
import pytest

from atlas_recall import dense
from atlas_recall.config import Config
from atlas_recall.corpus import load_corpus


class FakeCollection:
    def __init__(self, manifest, revisions):
        self.metadata = dict(manifest)
        self.rows = {key: {"key": key, "content_sha256": digest}
                     for key, digest in revisions.items()}
        self.query_calls = 0
        self.count_override = None

    def count(self):
        return len(self.rows) if self.count_override is None else self.count_override

    def get(self, include):
        assert include == ["metadatas"]
        return {"ids": list(self.rows), "metadatas": list(self.rows.values())}

    def query(self, query_texts, n_results):
        self.query_calls += 1
        selected = list(self.rows)[:n_results]
        return {"ids": [selected], "metadatas": [[self.rows[k] for k in selected]],
                "distances": [[0.1] * len(selected)]}

    def upsert(self, ids, documents, metadatas):
        self.rows.update(zip(ids, metadatas))


@pytest.fixture
def setup(tmp_path, monkeypatch):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "one.md").write_text("coffee brewing", encoding="utf-8")
    (notes / "two.md").write_text("bicycle maintenance", encoding="utf-8")
    cfg = Config(notes_dir=str(notes), dense_enabled=True)
    docs = load_corpus(cfg.notes_dir)
    manifest, revisions = dense._manifest(cfg, docs)
    collection = FakeCollection(manifest, revisions)
    monkeypatch.setattr(dense, "_collection", lambda *args, **kwargs: collection)
    return notes, cfg, docs, collection


def test_current_generation_validated_before_any_embedding_query(setup):
    _, cfg, docs, collection = setup
    digest = dense.validate_generation(cfg, docs)
    assert digest == collection.metadata["atlas_generation"]
    assert not collection.query_calls
    hits = dense.query_dense("coffee", cfg, topn=1, docs=docs, strict_index=True)
    assert len(hits) == 1 and hits[0]["content_sha256"] == docs[0]["content_sha256"]
    assert collection.query_calls == 1


@pytest.mark.parametrize("change", ["add", "edit-non-top", "delete", "model", "identity"])
def test_surviving_top_hit_cannot_hide_incomplete_generation(setup, change, tmp_path):
    notes, cfg, _, collection = setup
    if change == "add":
        (notes / "new.md").write_text("new note", encoding="utf-8")
    elif change == "edit-non-top":
        (notes / "two.md").write_text("changed unrelated note", encoding="utf-8")
    elif change == "delete":
        (notes / "two.md").unlink()
    elif change == "model":
        cfg.embed_model = "different"
    elif change == "identity":
        other = tmp_path / "another-corpus"
        other.mkdir()
        for source in notes.iterdir():
            (other / source.name).write_bytes(source.read_bytes())
        cfg.notes_dir = str(other)
    with pytest.raises(ValueError, match="manifest"):
        dense.query_dense("coffee", cfg, topn=1, strict_index=True)
    assert collection.query_calls == 0


def test_stored_manifest_and_count_are_not_enough(setup):
    _, cfg, docs, collection = setup
    assert dense.validate_generation(cfg, docs)
    collection.rows["two"]["content_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="revisions"):
        dense.query_dense("coffee", cfg, topn=1, docs=docs)
    assert collection.query_calls == 0
    collection.rows.pop("two")
    collection.count_override = 2
    with pytest.raises(ValueError, match="revisions"):
        dense.validate_generation(cfg, docs)


def test_legacy_generation_is_rejected_before_model_call(setup):
    _, cfg, docs, collection = setup
    collection.metadata = {}
    with pytest.raises(ValueError, match="manifest"):
        dense.query_dense("coffee", cfg, docs=docs, strict_index=False)
    assert collection.query_calls == 0


def test_index_dense_checks_complete_written_collection(tmp_path, monkeypatch):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "one.md").write_text("source note", encoding="utf-8")
    cfg = Config(notes_dir=str(notes), dense_enabled=True)
    captured = {}

    def collection(*args, **kwargs):
        assert kwargs["delete_existing"]
        captured["collection"] = FakeCollection(kwargs["manifest"], {})
        return captured["collection"]

    monkeypatch.setattr(dense, "_collection", collection)
    assert dense.index_dense(cfg) == 1
    c = captured["collection"]
    monkeypatch.setattr(dense, "_collection", lambda *a, **kw: c)
    assert dense.validate_generation(cfg, load_corpus(cfg.notes_dir))


def test_index_dense_rejects_partial_write(tmp_path, monkeypatch):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "one.md").write_text("first note", encoding="utf-8")
    (notes / "two.md").write_text("second note", encoding="utf-8")
    cfg = Config(notes_dir=str(notes), dense_enabled=True)

    class Partial(FakeCollection):
        def upsert(self, ids, documents, metadatas):
            super().upsert(ids[:1], documents[:1], metadatas[:1])

    monkeypatch.setattr(dense, "_collection", lambda *a, **kwargs: Partial(kwargs["manifest"], {}))
    with pytest.raises(ValueError, match="count"):
        dense.index_dense(cfg)
