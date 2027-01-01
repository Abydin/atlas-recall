"""Regression cases for Windows graph-copy stats and WAL corruption probing."""
from pathlib import Path
from types import SimpleNamespace
import os

import pytest

from atlas_recall import cli, config, graph_storage, knowledge


def _private_bytes(path, data):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def _simulate(st, *, ctime_offset=0, birth=42):
    return SimpleNamespace(
        st_dev=st.st_dev, st_ino=st.st_ino, st_size=st.st_size,
        st_mtime_ns=st.st_mtime_ns, st_ctime_ns=st.st_ctime_ns + ctime_offset,
        st_birthtime_ns=birth, st_mode=st.st_mode, st_nlink=st.st_nlink,
        st_uid=st.st_uid, st_file_attributes=getattr(st, "st_file_attributes", 0),
    )


@pytest.mark.parametrize("change", ["none", "birth", "descriptor"])
def test_corrupt_graph_copy_accepts_windows_path_handle_ctime_difference(tmp_path, monkeypatch, change):
    db, staged = tmp_path / "old.db", tmp_path / "stage.db"
    _private_bytes(db, b"original corrupted database")
    _private_bytes(staged, b"new database")
    old = db.stat()
    old_id = (old.st_dev, old.st_ino)
    original_file = graph_storage.file
    original_fstat = os.fstat
    comparator = graph_storage._same_opened_graph
    calls = 0

    def file(path, **kwargs):
        st = original_file(path, **kwargs)
        if st is not None and (st.st_dev, st.st_ino) == old_id:
            return _simulate(st)
        return st

    def fstat(fd):
        nonlocal calls
        st = original_fstat(fd)
        if (st.st_dev, st.st_ino) != old_id:
            return st
        calls += 1
        offset = 700 if change != "descriptor" or calls == 1 else 900
        return _simulate(st, ctime_offset=offset, birth=43 if change == "birth" else 42)

    monkeypatch.setattr(graph_storage, "file", file)
    monkeypatch.setattr(graph_storage.os, "fstat", fstat)
    # Simulate Windows semantics even on a POSIX CI worker; do not mutate
    # os.name globally (that changes pathlib's selected OS implementation).
    monkeypatch.setattr(graph_storage, "_same_opened_graph",
                        lambda by_path, by_fd, path, windows: comparator(
                            by_path, by_fd, path, windows=True))
    if change == "none":
        backup = graph_storage.backup_and_replace_corrupt_graph(db, staged, _simulate(old))
        assert backup.read_bytes() == b"original corrupted database"
        assert db.read_bytes() == b"new database"
        assert not staged.exists()
    else:
        with pytest.raises(graph_storage.UnsafeGraphStorage, match="graph changed"):
            graph_storage.backup_and_replace_corrupt_graph(db, staged, _simulate(old))
        assert db.read_bytes() == b"original corrupted database"
        assert staged.read_bytes() == b"new database"
        assert not list(tmp_path.glob("old.db.corrupt-*.bak"))


def _graph(tmp_path, close=True):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "a.md").write_text("[[b]]", encoding="utf-8")
    (notes / "b.md").write_text("b", encoding="utf-8")
    db = tmp_path / "graph.db"
    conn = knowledge.connect(db, notes_dir=str(notes))
    knowledge.run_index_pass(conn, notes)
    page_size = conn.execute("PRAGMA page_size").fetchone()[0]
    page = conn.execute("SELECT rootpage FROM sqlite_master WHERE name='docs'").fetchone()[0]
    if close:
        conn.close()
    return notes, db, conn, page_size, page


def test_blank_kind_means_unfiltered_trace(tmp_path):
    notes, db, conn, _, _ = _graph(tmp_path, close=False)
    try:
        expected = knowledge.trace(conn, "a", kind=None)
        assert expected and knowledge.trace(conn, "a", kind="") == expected
        assert knowledge.trace(conn, "a", kind="nonexistent") == []
    finally:
        conn.close()


def test_damaged_wal_header_database_rebuild_creates_no_probe_sidecars(tmp_path, monkeypatch):
    notes, db, _, page_size, page = _graph(tmp_path)
    assert db.read_bytes()[18:20] == b"\x02\x02"  # checkpointed WAL-mode header
    assert not graph_storage.has_sidecars(db)
    with db.open("r+b") as fh:
        fh.seek((page - 1) * page_size)
        fh.write(b"\xff")  # invalid b-tree page type, header remains intact
    damaged = db.read_bytes()
    assert knowledge.graph_is_corrupt(db)
    assert not graph_storage.has_sidecars(db)  # former probe made WAL+SHM
    assert db.read_bytes() == damaged

    cfg = config.Config(notes_dir=str(notes))
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr(cli, "_db_path", lambda *args, **kwargs: db)
    assert cli.main(["index", "--rebuild"]) == 0
    backups = list(db.parent.glob(db.name + ".corrupt-*.bak"))
    assert len(backups) == 1 and backups[0].read_bytes() == damaged
    assert not graph_storage.has_sidecars(db)
    conn = knowledge.connect(db, read_only=True, notes_dir=str(notes))
    try:
        assert knowledge.node(conn, "a")["body"] == "[[b]]"
    finally:
        conn.close()


def test_probe_does_not_use_immutable_when_live_wal_exists(tmp_path, monkeypatch):
    _, db, conn, _, _ = _graph(tmp_path, close=False)
    original_connect = knowledge.sqlite3.connect
    calls = []

    def spy(database, *args, **kwargs):
        calls.append(database)
        return original_connect(database, *args, **kwargs)

    monkeypatch.setattr(knowledge.sqlite3, "connect", spy)
    try:
        wal = Path(str(db) + "-wal")
        assert wal.exists()
        before = wal.read_bytes()
        assert not knowledge.graph_is_corrupt(db)
        assert calls == [db.as_uri() + "?mode=ro"]
        assert wal.read_bytes() == before
    finally:
        conn.close()
