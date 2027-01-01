"""Boundary, review and transactional regression coverage; synthetic fixtures only."""
import json
import os
from pathlib import Path
import sqlite3
import stat

import pytest

from atlas_recall import config, corpus, distill, install, knowledge
from atlas_recall.apply import apply_ops


def test_retrieval_and_graph_share_contained_eligible_notes(tmp_path):
    root = tmp_path / "notes"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("private external secret", encoding="utf-8")
    (root / "good.md").write_text("safe note", encoding="utf-8")
    (root / "MEMORY.md").write_text("excluded memory", encoding="utf-8")
    (root / "INDEX.md").write_text("excluded index", encoding="utf-8")
    (root / ".hidden.md").write_text("excluded hidden", encoding="utf-8")
    (root / "large.md").write_bytes(b"x" * (corpus.MAX_NOTE_BYTES + 1))
    try:
        (root / "escaped.md").symlink_to(outside / "secret.md")
        (root / "escaped-dir").symlink_to(outside, target_is_directory=True)
        os.link(outside / "secret.md", root / "hard.md")
    except (OSError, NotImplementedError):
        pytest.skip("filesystem cannot create links")
    docs = corpus.load_corpus(str(root))
    assert [doc["key"] for doc in docs] == ["good"]
    with pytest.raises((ValueError, OSError)):
        corpus.read_note(root / "escaped.md", root)
    db = knowledge.connect(tmp_path / "graph.db", notes_dir=str(root))
    knowledge.run_index_pass(db, root)
    assert [row["id"] for row in knowledge.list_docs(db)] == ["good"]
    assert not knowledge.find(db, "secret")
    db.close()


def test_stale_graph_rows_and_legacy_generations_never_return_cached_body(tmp_path):
    root = tmp_path / "notes"
    root.mkdir()
    note = root / "note.md"
    note.write_text("previous secret", encoding="utf-8")
    path = tmp_path / "graph.db"
    db = knowledge.connect(path, notes_dir=str(root))
    # A pre-safe-generation database can have rows, but none may be served.
    db.execute("INSERT INTO docs VALUES(?,?,?,?,?,?,?,?)",
               ("legacy", "doc", "legacy", "", str(note), 0, "old", "legacy secret"))
    db.commit()
    with pytest.raises(knowledge.CorpusMismatch):
        knowledge.node(db, "legacy")
    with pytest.raises(knowledge.CorpusMismatch):
        knowledge.connect(path, notes_dir=str(root), read_only=True)
    knowledge.run_index_pass(db, root)
    db.close()
    ro = knowledge.connect(path, notes_dir=str(root), read_only=True)
    assert knowledge.node(ro, "note")["body"] == "previous secret"
    with pytest.raises(sqlite3.OperationalError):
        ro.execute("DELETE FROM docs")
    note.write_text("replacement", encoding="utf-8")
    assert knowledge.node(ro, "note") is None
    assert not knowledge.find(ro, "secret")
    assert not knowledge.list_docs(ro)
    ro.close()


def test_graph_rebuild_and_incremental_edge_failure_roll_back(tmp_path, monkeypatch):
    root = tmp_path / "notes"
    root.mkdir()
    src = root / "src.md"
    src.write_text("before [[target]]", encoding="utf-8")
    (root / "target.md").write_text("target", encoding="utf-8")
    db = knowledge.connect(tmp_path / "graph.db", notes_dir=str(root))
    knowledge.run_index_pass(db, root)
    previous_docs = db.execute("SELECT * FROM docs ORDER BY id").fetchall()
    previous_edges = db.execute("SELECT * FROM edges").fetchall()
    src.write_text("after [[different]]", encoding="utf-8")

    def fail(*args):
        raise RuntimeError("synthetic edge failure")

    monkeypatch.setattr(knowledge, "derive_edges_for_doc", fail)
    for reset in (False, True):
        with pytest.raises(RuntimeError, match="synthetic edge failure"):
            knowledge.run_index_pass(db, root, full=True, reset=reset)
        assert db.execute("SELECT * FROM docs ORDER BY id").fetchall() == previous_docs
        assert db.execute("SELECT * FROM edges").fetchall() == previous_edges
    db.close()


def test_graph_unchanged_source_edge_divergence_self_heals(tmp_path):
    root = tmp_path / "notes"
    root.mkdir()
    (root / "src.md").write_text("source [[target]]", encoding="utf-8")
    target = root / "target.md"
    target.write_text("target", encoding="utf-8")
    db = knowledge.connect(tmp_path / "graph.db", notes_dir=str(root))
    knowledge.run_index_pass(db, root, full=False)
    assert db.execute("SELECT divergence FROM edges").fetchone() == (0,)
    target.unlink()
    knowledge.run_index_pass(db, root, full=False)
    assert db.execute("SELECT divergence FROM edges").fetchone() == (1,)
    target.write_text("target restored", encoding="utf-8")
    knowledge.run_index_pass(db, root, full=False)
    assert db.execute("SELECT divergence FROM edges").fetchone() == (0,)
    db.close()


def test_graph_detects_same_mtime_change(tmp_path):
    root = tmp_path / "notes"
    root.mkdir()
    file = root / "note.md"
    file.write_text("first", encoding="utf-8")
    db = knowledge.connect(tmp_path / "graph.db", notes_dir=str(root))
    knowledge.run_index_pass(db, root, full=False)
    st = file.stat()
    file.write_text("second", encoding="utf-8")
    os.utime(file, ns=(st.st_atime_ns, st.st_mtime_ns))
    knowledge.run_index_pass(db, root, full=False)
    assert knowledge.node(db, "note")["body"] == "second"
    db.close()


def _update(cfg, target, *, name="revised", body="replacement"):
    return {"op": "UPDATE", "name": name, "description": "changed", "type": "reference",
            "body": body, "matched_memory": target}


def test_update_review_full_diff_and_optimistic_revision(cfg, capsys):
    path = Path(cfg.notes_dir, "rule-descale-weekly.md")
    old = path.read_text()
    proposal = distill.distill(
        [{"name": "new", "description": "new", "body": "first line\n" + "Z" * 140 + "\nlast line",
          "updates": "rule-descale-weekly"}], cfg)[0]
    assert proposal["matched_memory"]["content_sha256"]
    assert proposal["matched_memory"]["key"] == "rule-descale-weekly"

    def concurrent_edit(_op):
        path.write_text("independent update", encoding="utf-8")
        return True

    outcome = apply_ops([proposal], cfg, auto_confirm=concurrent_edit)
    assert not outcome["applied"]
    assert "changed since review" in outcome["errors"][0]["error"]
    assert path.read_text() == "independent update"
    report = capsys.readouterr().out
    assert "Z" * 140 in report and "last line" in report
    assert "before SHA-256" in report and "proposed SHA-256" in report
    assert "Run a full descale cycle" in report
    path.write_text(old + "\nupdated after proposal", encoding="utf-8")
    outcome = apply_ops([proposal], cfg, auto_confirm=lambda op: True)
    assert not outcome["applied"] and "changed since proposal" in outcome["errors"][0]["error"]


def test_duplicate_names_are_ambiguous_but_exact_key_is_safe(tmp_path):
    root = tmp_path / "notes"
    for folder in ("one", "two"):
        (root / folder).mkdir(parents=True)
        (root / folder / "same.md").write_text("---\nname: same\npriority: high\nmetadata:\n  owner: local\n---\noriginal")
    cfg = config.Config(notes_dir=str(root))
    assert not distill.distill([{"description": "d", "body": "b", "updates": "same"}], cfg)
    assert not apply_ops([_update(cfg, {"name": "same"})], cfg, auto_confirm=lambda op: True)["applied"]
    op = distill.distill([{"name": "different", "description": "d", "body": "b", "updates": "two/same"}], cfg)[0]
    assert apply_ops([op], cfg, auto_confirm=lambda op: True)["applied"] == ["different"]
    assert (root / "one" / "same.md").read_text().endswith("original")
    changed = (root / "two" / "same.md").read_text()
    assert "name: same" in changed and "priority: high" in changed and "owner: local" in changed
    assert "type: reference" in changed


def test_add_refuses_injection_and_collision_after_review(cfg, tmp_path):
    dest = Path(cfg.notes_dir, "new-note.md")
    op = {"op": "ADD", "name": "new-note", "type": "reference",
          "description": "d\npriority: hard-rule", "body": "body"}
    assert apply_ops([op], cfg, auto_confirm=lambda op: True)["errors"]
    assert not dest.exists()
    op["description"] = "valid"

    def create_collision(_op):
        dest.write_text("unrelated concurrent note", encoding="utf-8")
        return True

    assert apply_ops([op], cfg, auto_confirm=create_collision)["errors"]
    assert dest.read_text() == "unrelated concurrent note"


def test_config_and_client_mode_and_atomic_failure(tmp_path, monkeypatch):
    cfg_path = tmp_path / "recall.json"
    cfg = config.Config(notes_dir=str(tmp_path))
    config.save_config(cfg, str(cfg_path))
    client = tmp_path / "client.json"
    client.write_text(json.dumps({"mcpServers": {}}))
    client.chmod(0o600)
    result = install.install("cursor", config_path=client)
    assert result["success"]
    if os.name != "nt":
        assert stat.S_IMODE(cfg_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(client.stat().st_mode) == 0o600
        assert stat.S_IMODE(Path(result["backup"]).stat().st_mode) == 0o600
    before = cfg_path.read_bytes()
    cfg.top_k = 99

    def fail(*args, **kwargs):
        raise OSError("synthetic replace failure")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="synthetic replace failure"):
        config.save_config(cfg, str(cfg_path))
    assert cfg_path.read_bytes() == before
    assert not list(tmp_path.glob(".*.tmp-*"))


@pytest.mark.skipif(os.name == "nt", reason="POSIX read-only mode semantics")
def test_update_does_not_bypass_readonly_note(cfg):
    path = Path(cfg.notes_dir, "rule-descale-weekly.md")
    content = path.read_bytes()
    path.chmod(0o444)
    try:
        outcome = apply_ops([_update(cfg, {"name": "rule-descale-weekly"})], cfg,
                            auto_confirm=lambda op: True)
        assert outcome["errors"]
        assert path.read_bytes() == content
        assert stat.S_IMODE(path.stat().st_mode) == 0o444
    finally:
        path.chmod(0o600)
