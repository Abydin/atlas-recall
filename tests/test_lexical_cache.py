import os
from pathlib import Path
from unittest.mock import patch

from atlas_recall.config import Config
from atlas_recall.lexical_cache import LexicalCache
from atlas_recall.retrieval import top_pointers


def test_incremental_cache_reads_only_changed_and_selected(tmp_path, monkeypatch):
    from atlas_recall import corpus, lexical_cache
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    notes = tmp_path / "notes"
    notes.mkdir()
    for n in range(50):
        (notes / f"note-{n}.md").write_text(f"boring note {n}", encoding="utf-8")
    target = notes / "target.md"
    target.write_text("needle unique", encoding="utf-8")
    cfg = Config(notes_dir=str(notes))
    original = corpus.read_note
    with (patch("atlas_recall.corpus.read_note", wraps=original) as reader,
          patch("atlas_recall.lexical_cache.tokenize", wraps=lexical_cache.tokenize) as tokenizer):
        assert [p["key"] for p in top_pointers("needle unique", cfg)] == ["target"]
        cold_calls = reader.call_count
        assert cold_calls >= 51
        assert tokenizer.call_count == 51
        reader.reset_mock()
        tokenizer.reset_mock()
        assert [p["key"] for p in top_pointers("needle unique", cfg)] == ["target"]
        assert reader.call_count == (52 if corpus.requires_content_verification() else 1)
        assert tokenizer.call_count == 0
        (notes / "note-2.md").write_text("one changed source", encoding="utf-8")
        reader.reset_mock()
        tokenizer.reset_mock()
        assert [p["key"] for p in top_pointers("needle unique", cfg)] == ["target"]
        assert reader.call_count == (52 if corpus.requires_content_verification() else 2)
        assert tokenizer.call_count == 1
        target.write_text("brandnew subject", encoding="utf-8")
        assert not top_pointers("needle unique", cfg)
        assert [p["key"] for p in top_pointers("brandnew subject", cfg)] == ["target"]
        target.unlink()
        assert not top_pointers("brandnew subject", cfg)
    dbs = list((tmp_path / ".atlas-recall").rglob("index.sqlite3"))
    assert len(dbs) == 1
    if os.name == "posix":
        assert dbs[0].stat().st_mode & 0o077 == 0
        assert dbs[0].parent.stat().st_mode & 0o077 == 0


def test_hydration_refuses_changed_cached_revision(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    notes = tmp_path / "notes"
    notes.mkdir()
    target = notes / "target.md"
    target.write_text("needle unique", encoding="utf-8")
    cfg = Config(notes_dir=str(notes))
    with LexicalCache(cfg) as cache:
        metadata = cache.metadata()[0]
        target.write_text("changed note content", encoding="utf-8")
        assert cache.hydrate(metadata) is None


def test_cache_ignores_symlink_replacement(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    notes = tmp_path / "notes"
    notes.mkdir()
    target = notes / "target.md"
    target.write_text("needle unique", encoding="utf-8")
    cfg = Config(notes_dir=str(notes))
    assert top_pointers("needle unique", cfg)
    external = tmp_path / "private.md"
    external.write_text("needle unique", encoding="utf-8")
    target.unlink()
    target.symlink_to(external)
    assert not top_pointers("needle unique", cfg)
