"""Graph review regressions on synthetic inputs only."""
import os
from pathlib import Path
import sqlite3
import stat

import pytest

from atlas_recall import cli, config, graph_storage, knowledge


def _root(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    return notes


def test_trace_kind_filter_precedes_neighbor_cap(tmp_path):
    notes = _root(tmp_path)
    (notes / "src.md").write_text(
        "---\nname: src\nderived_from: z-target\n---\n"
        + " ".join(f"[[a{i:03}]]" for i in range(105)), encoding="utf-8")
    (notes / "z-target.md").write_text("target", encoding="utf-8")
    conn = knowledge.connect(tmp_path / "graph.db", notes_dir=str(notes))
    try:
        knowledge.run_index_pass(conn, notes)
        assert len(knowledge.trace(conn, "src", depth=1)) == 100
        trace = knowledge.trace(conn, "src", depth=1, kind="derived-from")
        assert trace == [{"src": "src", "dst": "z-target", "kind": "derived-from",
                          "target_title": "z-target", "divergent": False, "depth": 1}]
    finally:
        conn.close()


def test_verify_materializes_unique_eligible_edges(tmp_path, monkeypatch):
    notes = _root(tmp_path)
    for i in range(10):
        (notes / f"d{i}.md").write_text(
            " ".join(f"[[d{j}]]" for j in range(10) if j != i), encoding="utf-8")
    conn = knowledge.connect(tmp_path / "graph.db", notes_dir=str(notes))
    try:
        knowledge.run_index_pass(conn, notes)
        conn.execute("UPDATE edges SET last_verified=rowid")
        conn.commit()
        (notes / "d0.md").unlink()
        monkeypatch.setattr(knowledge.time, "time", lambda: 1000)
        assert knowledge.verify(conn, limit=4)["checked"] == 4
        observed = []
        actual = knowledge.upsert_edge

        def record(conn, src, dst, kind, known_ids, now):
            observed.append((src, dst, kind))
            return actual(conn, src, dst, kind, known_ids, now)

        monkeypatch.setattr(knowledge, "upsert_edge", record)
        result = knowledge.verify(conn, limit=1000)
        assert result["checked"] == len(observed) == len(set(observed)) == 81
        assert all(src != "d0" for src, _, _ in observed)
        assert result["divergent"] == 9
    finally:
        conn.close()


def _corrupt_graph(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    notes = _root(tmp_path)
    (notes / "valid.md").write_text("fresh content", encoding="utf-8")
    cfg = config.Config(notes_dir=str(notes))
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    db = cli._db_path(cfg, migrate=False)
    db.parent.mkdir(parents=True, mode=0o700)
    fd = os.open(db, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    original = b"not an SQLite graph database\x00\xff"
    os.write(fd, original)
    os.close(fd)
    return db, notes, original


def test_explicit_rebuild_replaces_corrupt_graph_after_private_backup(tmp_path, monkeypatch, capsys):
    db, notes, original = _corrupt_graph(tmp_path, monkeypatch)
    assert cli.main(["index"]) != 0
    assert db.read_bytes() == original
    assert not list(db.parent.glob(db.name + ".corrupt-*.bak"))
    assert cli.main(["index", "--rebuild"]) == 0
    backups = list(db.parent.glob(db.name + ".corrupt-*.bak"))
    assert len(backups) == 1 and backups[0].read_bytes() == original
    if os.name == "posix":
        assert stat.S_IMODE(backups[0].stat().st_mode) == 0o600
        assert stat.S_IMODE(db.stat().st_mode) == 0o600
    assert not list(db.parent.glob(".recall-rebuild-*"))
    assert "recovered corrupt graph" in capsys.readouterr().err
    conn = knowledge.connect(db, read_only=True, notes_dir=str(notes))
    try:
        assert knowledge.node(conn, "valid")["body"] == "fresh content"
        assert conn.execute("PRAGMA quick_check").fetchall() == [("ok",)]
    finally:
        conn.close()


def test_corrupt_rebuild_failure_retains_original_and_cleans_staging(tmp_path, monkeypatch):
    db, _, original = _corrupt_graph(tmp_path, monkeypatch)

    def fail(*args, **kwargs):
        raise OSError("synthetic operational error during staging")

    monkeypatch.setattr(knowledge, "run_index_pass", fail)
    assert cli.main(["index", "--rebuild"]) != 0
    assert db.read_bytes() == original
    assert not list(db.parent.glob(db.name + ".corrupt-*.bak"))
    assert not list(db.parent.glob(".recall-rebuild-*"))


def test_failed_atomic_replace_retains_original_and_backup(tmp_path, monkeypatch):
    db, _, original = _corrupt_graph(tmp_path, monkeypatch)
    actual = os.replace

    def fail_graph_swap(src, dst, *args, **kwargs):
        if Path(dst) == db:
            raise OSError("synthetic atomic rename error")
        return actual(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", fail_graph_swap)
    assert cli.main(["index", "--rebuild"]) != 0
    assert db.read_bytes() == original
    backups = list(db.parent.glob(db.name + ".corrupt-*.bak"))
    assert len(backups) == 1 and backups[0].read_bytes() == original
    assert not list(db.parent.glob(".recall-rebuild-*"))


def test_corrupt_graph_recovery_refuses_sidecar_without_touching_it(tmp_path, monkeypatch):
    db, notes, original = _corrupt_graph(tmp_path, monkeypatch)
    wal = Path(str(db) + "-wal")
    fd = os.open(wal, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    os.write(fd, b"preserve-sidecar")
    os.close(fd)
    lock = knowledge.acquire_writer_lock(db)
    try:
        with pytest.raises(graph_storage.UnsafeGraphStorage, match="sidecar exists"):
            knowledge.recover_corrupt_graph(db, notes)
    finally:
        knowledge.release_writer_lock(lock)
    assert db.read_bytes() == original and wal.read_bytes() == b"preserve-sidecar"
    assert not list(db.parent.glob(".recall-rebuild-*"))


def test_invalid_utf8_is_excluded_not_generation_failure(tmp_path):
    notes = _root(tmp_path)
    invalid = notes / "invalid.md"
    invalid.write_text("old valid text", encoding="utf-8")
    valid = notes / "valid.md"
    valid.write_text("first", encoding="utf-8")
    conn = knowledge.connect(tmp_path / "graph.db", notes_dir=str(notes))
    try:
        knowledge.run_index_pass(conn, notes, full=False)
        invalid.write_bytes(b"\xff\xfe")
        (notes / "new-invalid.md").write_bytes(b"\xf0\xff")
        valid.write_text("updated", encoding="utf-8")
        stats = knowledge.run_index_pass(conn, notes, full=False)
        assert stats["skipped_invalid_utf8"] == 2
        assert knowledge.all_doc_ids(conn) == {"valid"}
        assert knowledge.node(conn, "valid")["body"] == "updated"
    finally:
        conn.close()


def test_operational_read_error_keeps_previous_generation(tmp_path, monkeypatch):
    notes = _root(tmp_path)
    note = notes / "note.md"
    note.write_text("previous", encoding="utf-8")
    conn = knowledge.connect(tmp_path / "graph.db", notes_dir=str(notes))
    try:
        knowledge.run_index_pass(conn, notes)
        note.write_text("changed", encoding="utf-8")

        def fail(*args, **kwargs):
            raise OSError("synthetic operational read error")

        monkeypatch.setattr(knowledge, "parse_doc", fail)
        with pytest.raises(OSError, match="operational read error"):
            knowledge.run_index_pass(conn, notes)
        assert conn.execute("SELECT body FROM docs WHERE id='note'").fetchone() == ("previous",)
    finally:
        conn.close()


def test_corruption_classifier_does_not_retry_operational_failures():
    assert knowledge.is_corrupt_sqlite(sqlite3.DatabaseError("file is not a database"))
    assert not knowledge.is_corrupt_sqlite(sqlite3.OperationalError("disk I/O error"))
    assert not knowledge.is_corrupt_sqlite(sqlite3.OperationalError("database is locked"))
