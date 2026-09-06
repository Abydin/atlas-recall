from pathlib import Path
import os
import time

import pytest

from atlas_recall import knowledge


def _fresh_conn(tmp_path):
    return knowledge.connect(tmp_path / "recall.db", fresh=True)


def test_index_pass_discovers_all_notes(notes_dir, tmp_path):
    conn = _fresh_conn(tmp_path)
    stats = knowledge.run_index_pass(conn, Path(notes_dir), full=True)
    assert stats["discovered"] == 5
    assert stats["changed"] == 5


def test_find_matches_body_text(notes_dir, tmp_path):
    conn = _fresh_conn(tmp_path)
    knowledge.run_index_pass(conn, Path(notes_dir), full=True)
    hits = knowledge.find(conn, "descale")
    assert any(h["id"] == "rule-descale-weekly" for h in hits)


def test_list_docs_returns_all_indexed_notes(notes_dir, tmp_path):
    conn = _fresh_conn(tmp_path)
    knowledge.run_index_pass(conn, Path(notes_dir), full=True)
    rows = knowledge.list_docs(conn)
    assert {r["id"] for r in rows} == {
        "rule-descale-weekly",
        "reference-bike-maintenance-log",
        "gear-inventory",
        "rule-check-tire-pressure",
        "loose-ride-notes",
    }


def test_list_docs_filters_by_type(notes_dir, tmp_path):
    conn = _fresh_conn(tmp_path)
    knowledge.run_index_pass(conn, Path(notes_dir), full=True)
    rows = knowledge.list_docs(conn, doc_type="reference")
    assert rows == [{
        "id": "reference-bike-maintenance-log", "type": "reference",
        "title": "reference-bike-maintenance-log",
        "description": "where the bike maintenance log lives and how it's updated",
        "path": rows[0]["path"], "mtime_ns": rows[0]["mtime_ns"],
    }]


def test_list_docs_respects_limit(notes_dir, tmp_path):
    conn = _fresh_conn(tmp_path)
    knowledge.run_index_pass(conn, Path(notes_dir), full=True)
    rows = knowledge.list_docs(conn, limit=2)
    assert len(rows) == 2


def test_node_reports_wikilink_edge(notes_dir, tmp_path):
    conn = _fresh_conn(tmp_path)
    knowledge.run_index_pass(conn, Path(notes_dir), full=True)
    n = knowledge.node(conn, "reference-bike-maintenance-log")
    assert n is not None
    dsts = {e["dst"] for e in n["edges"]}
    assert "gear-inventory" in dsts
    assert all(not e["divergent"] for e in n["edges"])


def test_verify_flags_broken_wikilink(notes_dir, tmp_path):
    # Add a note with a link to a note that doesn't exist.
    Path(notes_dir, "dangling.md").write_text(
        "---\nname: dangling\n---\n\nSee [[nonexistent-target]] for details.\n"
    )
    conn = _fresh_conn(tmp_path)
    knowledge.run_index_pass(conn, Path(notes_dir), full=True)
    result = knowledge.verify(conn, limit=50)
    assert result["divergent"] >= 1
    assert any(e["dst"] == "nonexistent-target" for e in result["divergent_edges"])


def test_trace_follows_links_two_hops(notes_dir, tmp_path):
    conn = _fresh_conn(tmp_path)
    knowledge.run_index_pass(conn, Path(notes_dir), full=True)
    rows = knowledge.trace(conn, "rule-check-tire-pressure", depth=2)
    dsts = {r["dst"] for r in rows}
    assert "rule-descale-weekly" in dsts


def test_map_topic_returns_hits_with_neighbors(notes_dir, tmp_path):
    conn = _fresh_conn(tmp_path)
    knowledge.run_index_pass(conn, Path(notes_dir), full=True)
    result = knowledge.map_topic(conn, "maintenance log")
    assert result["hits"]
    assert result["hits"][0]["id"] == "reference-bike-maintenance-log"
    assert result["hits"][0]["neighbors"]


def test_incremental_index_detects_edits_within_one_second(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    note = notes / "note.md"
    note.write_text("---\nname: note\n---\n\nfirst", encoding="utf-8")
    conn = _fresh_conn(tmp_path)
    knowledge.run_index_pass(conn, notes, full=False)

    note.write_text("---\nname: note\n---\n\nsecond", encoding="utf-8")
    stats = knowledge.run_index_pass(conn, notes, full=False)

    assert stats["changed"] == 1
    assert conn.execute("SELECT body FROM docs WHERE id = 'note'").fetchone()[0] == "\nsecond"


def test_incremental_index_removes_old_id_when_frontmatter_name_changes(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    note = notes / "note.md"
    note.write_text("---\nname: old-id\n---\n\nfirst", encoding="utf-8")
    conn = _fresh_conn(tmp_path)
    knowledge.run_index_pass(conn, notes, full=False)

    note.write_text("---\nname: new-id\n---\n\nsecond", encoding="utf-8")
    # Make this test independent of filesystem timestamp granularity while
    # the prior test exercises the no-sleep same-second path.
    now = time.time() + 2
    os.utime(note, (now, now))
    knowledge.run_index_pass(conn, notes, full=False)

    assert conn.execute("SELECT id FROM docs ORDER BY id").fetchall() == [("new-id",)]


def test_index_rejects_duplicate_frontmatter_ids(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "one.md").write_text("---\nname: same\n---\n\none", encoding="utf-8")
    (notes / "two.md").write_text("---\nname: same\n---\n\ntwo", encoding="utf-8")
    conn = _fresh_conn(tmp_path)

    with pytest.raises(ValueError, match="duplicate note id"):
        knowledge.run_index_pass(conn, notes, full=True)


def test_wikilink_regex_parity_with_retrieval_side():
    """corpus.py's retrieval-side wikilink expansion and knowledge.py's
    graph-edge deriver must agree on what a wikilink target looks like --
    a hand-written link with a space or a slash must resolve (or fail to
    resolve) identically on both sides. Regression guard for the shipped
    0.2.1 bug where corpus.py used `[^\\]]+` and knowledge.py used
    `[A-Za-z0-9_.\\-]+`, so `[[my note]]` and `[[folder/note]]` expanded
    for retrieval but were silently invisible to trace/map/verify."""
    from atlas_recall import corpus, knowledge
    from atlas_recall.corpus import wikilinks
    from atlas_recall.knowledge import extract_wikilinks

    # Structural guard, not just behavioral: this must be the SAME compiled
    # pattern object, not merely one that happens to match the same three
    # cases below -- a redefinition that passed the three cases by luck
    # would still be a regression.
    assert knowledge.WIKILINK_RE is corpus.WIKILINK_RE

    cases = ["[[my note]]", "[[folder/note]]", "[[plain-note]]"]
    for case in cases:
        body = f"See {case} for details."
        retrieval_hit = bool(wikilinks(body))
        graph_hit = bool(extract_wikilinks(body))
        assert retrieval_hit == graph_hit, f"{case!r} diverged: retrieval={retrieval_hit} graph={graph_hit}"
        # both sides must actually resolve these three cases, not just agree
        assert retrieval_hit is True


def test_derive_edges_reads_supersedes_and_derived_from():
    """The two typed-edge keys apply.py's frontmatter passthrough must
    preserve on write -- knowledge.py's edge deriver reads these exact
    key names."""
    from atlas_recall import knowledge as k

    d = {
        "id": "new-note",
        "body": "no wikilinks here",
        "meta": {"supersedes": "old-note", "derived_from": "source-note"},
    }
    edges = k.derive_edges_for_doc(d, ids={"new-note", "old-note", "source-note"})
    assert ("new-note", "old-note", "supersedes") in edges
    assert ("new-note", "source-note", "derived-from") in edges
