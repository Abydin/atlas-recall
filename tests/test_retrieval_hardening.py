import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

from atlas_recall.config import Config
from atlas_recall.corpus import load_corpus
from atlas_recall.eval_fixture import NOTES
from atlas_recall.hook import build_context
from atlas_recall.retrieval import (
    MAX_CONTEXT_BYTES, MAX_NOTE_BYTES, MAX_POINTERS, format_pointer_block,
    public_pointers, score_docs, top_pointers,
)


def test_single_and_two_note_corpora_and_unicode(tmp_path):
    cfg = Config(notes_dir=str(tmp_path))
    (tmp_path / "one.md").write_text("Kafka topic partition. 数据库迁移记录", encoding="utf-8")
    assert [p["key"] for p in top_pointers("Kafka topic partition", cfg)] == ["one"]
    assert [p["key"] for p in top_pointers("数据库迁移", cfg)] == ["one"]
    (tmp_path / "two.md").write_text("Kafka offsets", encoding="utf-8")
    assert [p["key"] for p in top_pointers("Kafka topic partition", cfg)] == ["one"]
    assert {p["key"] for p in top_pointers("Kafka", cfg)} == {"one", "two"}


def test_hard_negative_queries_abstain(tmp_path):
    for name, text in NOTES.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    cfg = Config(notes_dir=str(tmp_path))
    docs = load_corpus(cfg.notes_dir)
    queries = [
        "what is the best jazz chain for a trumpet?",
        "does my neighbor's cat like coffee shops",
        "can I renew my car registration?",
        "how does passport authentication use a cryptographic app",
        "what is the weather schedule for tomorrow",
        "how can I charge my electric bike battery",
        "why is the lead character in this book named Orchard",
    ]
    assert all(not top_pointers(q, cfg, docs=docs) for q in queries)
    assert top_pointers("sourdough starter feeding ratio", cfg, docs=docs)
    # Admission is not a classifier claiming universal semantic coverage.
    assert not top_pointers("how do I keep my sourdough alive", cfg, docs=docs)


def test_context_and_json_total_budget(tmp_path):
    body = "needle café 数据库 " * 3000
    for i in range(20):
        (tmp_path / f"{i:02}.md").write_text(
            "---\npriority: high\n---\n" + body, encoding="utf-8")
    cfg = Config(notes_dir=str(tmp_path), top_k=100)
    docs = load_corpus(cfg.notes_dir)
    pointers = top_pointers("needle café", cfg, docs=docs)
    assert 0 < len(pointers) <= MAX_POINTERS
    assert all(p["body_truncated"] and len(p["body"].encode()) <= MAX_NOTE_BYTES for p in pointers)
    assert all("tokens_text" not in p for p in pointers)
    assert len(json.dumps({"pointers": pointers}, ensure_ascii=True).encode()) <= MAX_CONTEXT_BYTES
    assert len(format_pointer_block(pointers).encode()) <= MAX_CONTEXT_BYTES
    cfg.top_k = -1
    assert not top_pointers("needle café", cfg, docs=docs)


def test_duplicate_names_and_wikilinks_are_exact_and_stable(tmp_path):
    for directory in ("one", "two"):
        (tmp_path / directory).mkdir()
        (tmp_path / directory / "shared.md").write_text(
            "---\nname: duplicate\npriority: high\n---\nneedle topic",
            encoding="utf-8")
    (tmp_path / "root.md").write_text("needle topic [[duplicate]] [[two/shared]]", encoding="utf-8")
    cfg = Config(notes_dir=str(tmp_path), top_k=1)
    docs = load_corpus(cfg.notes_dir)
    by_key = {d["key"]: d for d in docs}
    scores = [(by_key[k], 0.01) for k in ("root", "one/shared", "two/shared")]
    with patch("atlas_recall.retrieval.score_docs", return_value=scores):
        assert [p["key"] for p in top_pointers("needle topic", cfg, docs=docs)] == ["root", "two/shared"]


def test_hook_rules_and_triggers_share_budget(tmp_path):
    (tmp_path / "rules.txt").write_text("rule " * 1100, encoding="utf-8")
    cfg = Config(notes_dir=str(tmp_path), rules_path=str(tmp_path / "rules.txt"),
                 keyword_rules=[(["needle"], "trigger " * 200)])
    (tmp_path / "note.md").write_text("---\npriority: high\n---\nneedle " * 500,
                                     encoding="utf-8")
    output = build_context("needle details", cfg)
    assert "== HARD RULES (enforced) ==" in output
    assert len(output.encode()) <= MAX_CONTEXT_BYTES
    (tmp_path / "rules.txt").write_text("do not skip a safety instruction " * 2000, encoding="utf-8")
    output = build_context("needle details", cfg)
    assert "RULES NOT INJECTED" in output
    assert "HARD RULES (enforced)" not in output


def test_hook_deadline_covers_rules_phase(tmp_path):
    cfg = Config(notes_dir=str(tmp_path), rules_path=str(tmp_path / "rules.txt"))
    release = threading.Event()
    entered = threading.Event()

    def blocked(_):
        entered.set()
        release.wait(1)
        return "late rule"

    with patch("atlas_recall.hook._rules_block", side_effect=blocked):
        try:
            start = time.monotonic()
            assert build_context("needle details", cfg, timeout=0.05) == ""
            assert entered.is_set()
            assert time.monotonic() - start < 0.5
        finally:
            release.set()


def test_dense_revision_gate(tmp_path):
    cfg = Config(notes_dir=str(tmp_path), dense_enabled=True)
    docs = [{"key": "one", "name": "one", "priority": "normal",
             "tokens_text": "unrelated", "mtime": time.time(),
             "content_sha256": "current"}]
    with patch("atlas_recall.dense.ollama_reachable", return_value=True):
        with patch("atlas_recall.dense.query_dense", return_value=[
            {"key": "one", "distance": 0.1, "content_sha256": "stale"}]):
            assert score_docs("semantic result", docs, cfg) == []
        with patch("atlas_recall.dense.query_dense", return_value=[
            {"key": "one", "distance": 0.1, "content_sha256": "current"}]):
            assert [doc["key"] for doc, _ in score_docs("semantic result", docs, cfg)] == ["one"]


def test_cli_json_has_no_unbounded_raw_note(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "one.md").write_text("---\npriority: high\n---\n" + "needle " * 10000,
                                 encoding="utf-8")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"notes_dir": str(notes)}), encoding="utf-8")
    env = {**os.environ, "HOME": str(tmp_path), "ATLAS_RECALL_CONFIG": str(config)}
    result = subprocess.run([sys.executable, "-m", "atlas_recall.cli", "query",
                             "--json", "needle"], env=env, text=True,
                            capture_output=True, check=True)
    data = json.loads(result.stdout)
    assert data and data[0]["body_truncated"]
    assert "tokens_text" not in data[0]
    assert len(result.stdout.encode()) <= MAX_CONTEXT_BYTES


def test_mcp_structured_results_are_bounded_and_no_raw_tokens(tmp_path, monkeypatch):
    import pytest
    pytest.importorskip("mcp")
    from atlas_recall import server
    for i in range(20):
        (tmp_path / f"note{i}.md").write_text(
            "---\npriority: high\n---\n" + "needle café " * 5000, encoding="utf-8")
    cfg = Config(notes_dir=str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(server, "load_config", lambda: cfg)
    payload = server.recall_query("needle café", top_k=10000)
    assert payload["pointers"]
    assert len(json.dumps(payload).encode()) <= MAX_CONTEXT_BYTES
    assert all("tokens_text" not in row for row in payload["pointers"])
    assert server.recall_query("needle café", top_k=-1) == {"pointers": []}
    assert server.recall_list_notes(limit=-1) == {"results": []}
    assert server.recall_search("needle", n=-1) == {"results": []}
    assert server.recall_verify(limit=-1)["checked"] == 0
    edges = [{"dst": f"destination{i}", "target_title": "x" * 2000}
             for i in range(100)]
    node = server._bounded_node({"id": "one", "body": "needle " * 50000, "edges": edges})
    assert node["body_truncated"]
    assert node["edges_truncated"]
    assert len(json.dumps(node).encode()) <= MAX_CONTEXT_BYTES


def test_provenance_reports_only_contributing_retrievers(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "one.md").write_text("needle topic", encoding="utf-8")
    docs = load_corpus(str(notes))
    cfg = Config(notes_dir=str(notes))
    assert top_pointers("needle topic", cfg, docs=docs)[0]["why"] == "BM25 lexical retrieval"

    cfg.dense_enabled = True
    with patch("atlas_recall.dense.ollama_reachable", return_value=False):
        assert top_pointers("needle topic", cfg, docs=docs)[0]["why"] == "BM25 lexical retrieval"
    with patch("atlas_recall.dense.ollama_reachable", return_value=True):
        with patch("atlas_recall.dense.query_dense", return_value=[
            {"key": "one", "distance": 0.1, "content_sha256": "stale"}]):
            assert top_pointers("needle topic", cfg, docs=docs)[0]["why"] == "BM25 lexical retrieval"
        with patch("atlas_recall.dense.query_dense", return_value=[
            {"key": "one", "distance": 0.1, "content_sha256": docs[0]["content_sha256"]}]):
            assert top_pointers("needle topic", cfg, docs=docs)[0]["why"] == "BM25 + dense semantic retrieval (RRF fusion)"
            assert top_pointers("unrelated paraphrase", cfg, docs=docs)[0]["why"] == "dense semantic retrieval"
