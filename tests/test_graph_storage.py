"""Regression tests for graph storage permissions and safe migrations."""
import os
from pathlib import Path
import stat

import pytest

from atlas_recall import cli, config, graph_storage, knowledge


def _sample(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "note.md").write_text("current searchable note", encoding="utf-8")
    return notes


def _build(db, notes):
    conn = knowledge.connect(db, notes_dir=str(notes))
    knowledge.run_index_pass(conn, notes)
    conn.close()


def _mode(path):
    return stat.S_IMODE(path.stat().st_mode)


@pytest.mark.skipif(os.name != "posix", reason="POSIX owner/mode rules")
def test_new_graph_is_private_even_after_lexical_sibling_created(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    notes = _sample(tmp_path)
    cfg = config.Config(notes_dir=str(notes))
    db = cli._db_path(cfg, migrate=False)
    corpus_dir = db.parent.parent
    corpus_dir.mkdir(parents=True)
    corpus_dir.chmod(0o755)
    lexical = corpus_dir / "lexical-v1"
    lexical.mkdir(mode=0o700)
    lock = knowledge.acquire_writer_lock(db)
    try:
        conn = knowledge.connect(db, notes_dir=str(notes))
        knowledge.run_index_pass(conn, notes)
        assert _mode(db) == 0o600
        assert _mode(db.parent) == 0o700
        assert _mode(Path(str(db) + ".lock")) == 0o600
        for suffix in graph_storage.SIDECARS:
            path = Path(str(db) + suffix)
            if path.exists():
                assert _mode(path) == 0o600
        conn.close()
    finally:
        knowledge.release_writer_lock(lock)
    assert _mode(corpus_dir) == 0o755
    assert _mode(lexical) == 0o700


@pytest.mark.skipif(os.name != "posix", reason="POSIX owner/mode rules")
def test_insecure_graph_rebuild_refuses_without_chmod_or_sqlite_open(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    notes = _sample(tmp_path)
    cfg = config.Config(notes_dir=str(notes))
    db = cli._db_path(cfg, migrate=False)
    _build(db, notes)
    db.chmod(0o644)
    content = db.read_bytes()
    lock = Path(str(db) + ".lock")
    with pytest.raises(knowledge.CorpusMismatch, match="not private"):
        knowledge.connect(db, read_only=True, notes_dir=str(notes))
    with pytest.raises(knowledge.CorpusMismatch, match="not private"):
        knowledge.connect(db, notes_dir=str(notes))
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    assert cli.main(["index", "--rebuild"]) != 0
    assert db.read_bytes() == content and _mode(db) == 0o644
    assert not lock.exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX owner/mode rules")
def test_existing_shared_parent_refused_without_permission_change(tmp_path):
    root = tmp_path / "shared"
    root.mkdir()
    root.chmod(0o755)
    with pytest.raises(knowledge.CorpusMismatch, match="not private"):
        knowledge.connect(root / "graph.db")
    assert _mode(root) == 0o755
    assert list(root.iterdir()) == []


def test_hardlinked_graph_rejected_and_alias_unchanged(tmp_path):
    notes = _sample(tmp_path)
    db = tmp_path / "graph.db"
    _build(db, notes)
    alias = tmp_path / "attacker.db"
    try:
        os.link(db, alias)
    except OSError:
        pytest.skip("filesystem has no hardlink support")
    before = alias.read_bytes()
    with pytest.raises(knowledge.CorpusMismatch, match="singly-linked"):
        knowledge.connect(db)
    with pytest.raises(graph_storage.UnsafeGraphStorage, match="singly-linked"):
        knowledge.acquire_writer_lock(db)
    assert alias.read_bytes() == before and db.read_bytes() == before
    assert not Path(str(db) + ".lock").exists()


@pytest.mark.parametrize("suffix", (*graph_storage.SIDECARS, ".lock"))
def test_unsafe_sidecars_are_rejected_before_open_or_write(tmp_path, suffix):
    notes = _sample(tmp_path)
    db = tmp_path / "graph.db"
    _build(db, notes)
    sidecar = Path(str(db) + suffix)
    external = tmp_path / "external"
    external.write_bytes(b"untouchable")
    try:
        sidecar.symlink_to(external)
    except (OSError, NotImplementedError):
        pytest.skip("filesystem has no symlink support")
    with pytest.raises(knowledge.CorpusMismatch, match="singly-linked"):
        knowledge.connect(db, read_only=True)
    with pytest.raises(graph_storage.UnsafeGraphStorage, match="singly-linked"):
        knowledge.acquire_writer_lock(db)
    assert external.read_bytes() == b"untouchable"
    assert sidecar.is_symlink()


@pytest.mark.skipif(os.name != "posix", reason="POSIX owner/mode rules")
def test_insecure_sidecar_refused_without_chmod(tmp_path):
    notes = _sample(tmp_path)
    db = tmp_path / "graph.db"
    _build(db, notes)
    sidecar = Path(str(db) + "-journal")
    sidecar.write_bytes(b"legacy")
    sidecar.chmod(0o644)
    with pytest.raises(knowledge.CorpusMismatch, match="not private"):
        knowledge.connect(db)
    assert sidecar.read_bytes() == b"legacy"
    assert _mode(sidecar) == 0o644


@pytest.mark.skipif(os.name != "posix", reason="POSIX owner/mode rules")
def test_insecure_legacy_left_alone_without_read_or_lock(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    notes = _sample(tmp_path)
    cfg = config.Config(notes_dir=str(notes))
    new_path = cli._db_path(cfg, migrate=False)
    legacy = new_path.parent.parent / "recall.db"
    _build(legacy, notes)
    legacy.chmod(0o644)
    before = legacy.read_bytes()

    def unexpected_read(*args):
        raise AssertionError("unsafe legacy file must never be read")

    monkeypatch.setattr(cli, "_legacy_meta_notes_dir", unexpected_read)
    assert cli._db_path(cfg) == new_path and not new_path.exists()
    assert not Path(str(legacy) + ".lock").exists()
    assert legacy.read_bytes() == before and _mode(legacy) == 0o644
    _build(new_path, notes)
    assert _mode(new_path) == 0o600


def test_legacy_active_sidecar_prevents_migration(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    notes = _sample(tmp_path)
    cfg = config.Config(notes_dir=str(notes))
    new_path = cli._db_path(cfg, migrate=False)
    legacy = new_path.parent.parent / "recall.db"
    _build(legacy, notes)
    sidecar = Path(str(legacy) + "-wal")
    fd = os.open(sidecar, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.write(fd, b"active")
    os.close(fd)
    assert cli._db_path(cfg) == new_path and not new_path.exists()
    assert legacy.exists() and sidecar.read_bytes() == b"active"
    assert not Path(str(legacy) + ".lock").exists()
