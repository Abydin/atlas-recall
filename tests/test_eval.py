"""
Tests for `recall eval` (src/atlas_recall/eval.py + eval_fixture.py). This
harness is also the regression coverage for retrieval.py that the built-in
labeled fixture was designed to double as -- if a change to score_docs()
or bm25.py silently regresses hit rate on real-shaped queries, these tests
catch it the same way test_retrieval.py's unit tests catch a scoring-math
regression.
"""
from __future__ import annotations

import pytest

from atlas_recall import eval as eval_mod
from atlas_recall.config import Config
from atlas_recall.corpus import load_corpus
from atlas_recall.eval_fixture import LABELS, NOTES


@pytest.fixture
def fixture_cfg(tmp_path):
    notes_dir = eval_mod.materialize_fixture(str(tmp_path / "fixture-notes"), NOTES)
    return Config(notes_dir=notes_dir, dense_enabled=False)


def test_precision_at_k_positive_case():
    assert eval_mod.precision_at_k(["a", "b", "c"], "a") == pytest.approx(1 / 3)
    assert eval_mod.precision_at_k(["b", "c"], "a") == 0.0
    assert eval_mod.precision_at_k([], "a") == 0.0


def test_precision_at_k_negative_control():
    assert eval_mod.precision_at_k([], None) == 1.0
    assert eval_mod.precision_at_k(["a"], None) == 0.0


def test_hit_at_k_positive_case():
    assert eval_mod.hit_at_k(["x", "a", "y"], "a") == 1.0
    assert eval_mod.hit_at_k(["x", "y"], "a") == 0.0


def test_hit_at_k_negative_control():
    assert eval_mod.hit_at_k([], None) == 1.0
    assert eval_mod.hit_at_k(["x"], None) == 0.0


def test_materialize_fixture_writes_every_note(tmp_path):
    notes_dir = eval_mod.materialize_fixture(str(tmp_path / "out"), NOTES)
    docs = load_corpus(notes_dir)
    assert len(docs) == len(NOTES)
    assert {d["name"] for d in docs} == {
        n["name"] for n in (_frontmatter_name(text) for text in NOTES.values())
    }


def _frontmatter_name(text: str) -> dict:
    for line in text.splitlines():
        if line.startswith("name:"):
            return {"name": line.split(":", 1)[1].strip()}
    raise AssertionError("fixture note missing a name: frontmatter field")


def test_fixture_labels_all_reference_real_fixture_notes():
    """A labeled query set drifting out of sync with its own corpus should
    never happen silently -- every non-None expected name in LABELS must
    resolve to an actual fixture note."""
    known_names = {_frontmatter_name(text)["name"] for text in NOTES.values()}
    for _query, expected in LABELS:
        if expected is not None:
            values = [expected] if isinstance(expected, str) else expected
            assert set(values) <= known_names, f"label references unknown note {expected!r}"


def test_run_eval_reports_no_missing_labels(fixture_cfg):
    result = eval_mod.run_eval(fixture_cfg, LABELS, k=3)
    assert result["missing"] == []


def test_run_eval_fixture_scores_hard_negatives_separately(fixture_cfg):
    """Track positive hit rate and hard-negative rejection independently."""
    result = eval_mod.run_eval(fixture_cfg, LABELS, k=3)
    assert result["summary"]["hybrid_hit_rate"] >= 0.9
    # Hard negatives must be included and scored independently of positives.
    assert result["summary"]["n_positive"] == 20
    assert result["summary"]["n_negative"] == 7
    assert 0.0 <= result["summary"]["hybrid_rejection_rate"] <= 1.0


def test_run_eval_dense_only_degrades_to_empty_without_raising(fixture_cfg):
    """No chromadb/Ollama in the test environment -- the dense-only arm
    must degrade to empty results for every query, never raise, matching
    retrieval.py's own dense degrade contract."""
    result = eval_mod.run_eval(fixture_cfg, LABELS, k=3)
    assert all(row["dense"] == [] for row in result["rows"])


def test_format_report_includes_both_arms_and_ceiling_disclaimer(fixture_cfg):
    result = eval_mod.run_eval(fixture_cfg, LABELS, k=3)
    report = eval_mod.format_report(result, k=3, source="fixture")
    assert "dense-only" in report
    assert "hybrid RRF" in report
    assert "16.1" in report and "2.9" in report  # the reproducibility-ceiling disclaimer


def test_run_eval_flags_a_label_naming_a_note_not_in_the_corpus(fixture_cfg):
    result = eval_mod.run_eval(fixture_cfg, [("some query", "note-that-does-not-exist")], k=3)
    assert result["missing"] == ["note-that-does-not-exist"]


def test_multi_relevant_metrics_are_independent():
    assert eval_mod.precision_at_k(["a", "b", "wrong"], ["a", "b", "c"]) == pytest.approx(2 / 3)
    assert eval_mod.recall_at_k(["a", "b", "wrong"], ["a", "b", "c"]) == pytest.approx(2 / 3)
    assert eval_mod.hit_at_k(["a"], ["a", "b", "c"]) == 1.0


def test_eval_reports_actual_full_bundle_including_wikilinks_and_bytes(fixture_cfg, monkeypatch):
    docs = load_corpus(fixture_cfg.notes_dir)
    first, second = docs[:2]
    calls = []

    def fake_top(query, config, docs=None, now=None, cache_parent=None):
        calls.append((query, config.top_k, docs))
        return [{**first, "why": "retrieved", "score": 1.0},
                {**second, "why": "wikilink from first", "score": 0.0}]

    monkeypatch.setattr(eval_mod, "top_pointers", fake_top)
    result = eval_mod.run_eval(fixture_cfg, [("query", [first["key"], second["key"]])], k=1)
    row = result["rows"][0]
    assert calls == [("query", 1, None)]  # live corpus read belongs inside timed query
    assert row["hybrid"] == [first["key"], second["key"]]
    assert row["hybrid_recall"] == 1.0
    assert row["context_bytes"] > 0
    summary = result["summary"]
    assert summary["hybrid_max_returned"] == 2
    assert summary["hybrid_p50_ms"] >= 0
    assert summary["hybrid_p95_ms"] >= summary["hybrid_p50_ms"]


def test_unavailable_dense_is_not_counted_as_success(fixture_cfg):
    result = eval_mod.run_eval(fixture_cfg, [("nothing xyzzy", None)], k=3)
    assert result["dense_status"] == "disabled"
    assert result["summary"]["dense_hit_rate"] is None
    assert result["summary"]["dense_rejection_rate"] is None
    assert result["summary"]["hybrid_hit_rate"] is None  # no positive labels
    assert result["summary"]["hybrid_rejection_rate"] == 1.0


def test_expected_key_wins_and_ambiguous_display_names_are_flagged(tmp_path):
    for folder in ("a", "b"):
        notes = tmp_path / folder
        notes.mkdir()
        (notes / "topic.md").write_text("unrelated")
    cfg = Config(notes_dir=str(tmp_path))
    result = eval_mod.run_eval(cfg, [("topic", "topic"), ("topic", "a/topic"), ("topic", "nope")], k=1)
    assert result["ambiguous"] == ["topic"]
    assert result["missing"] == ["nope"]
    assert result["summary"]["n_valid"] == 1


def test_label_validation_rejects_accidental_negatives_and_malformed_lists():
    assert eval_mod.parse_labels([{"query": "q", "expected": ["a", "b"]}]) == [("q", ["a", "b"])]
    for invalid in ([{"query": "q"}], [{"query": "q", "expected": [1]}], [{"query": "", "expected": None}], [{}], {}):
        with pytest.raises(ValueError):
            eval_mod.parse_labels(invalid)


def test_rejection_is_separate_from_positive_recall(fixture_cfg, monkeypatch):
    docs = load_corpus(fixture_cfg.notes_dir)
    first = docs[0]
    monkeypatch.setattr(eval_mod, "top_pointers", lambda *args, **kwargs: [
        {**first, "why": "retrieved", "score": 1.0}
    ])
    result = eval_mod.run_eval(fixture_cfg, [("positive", first["key"]), ("negative", None)], k=3)
    assert result["summary"]["hybrid_hit_rate"] == 1.0
    assert result["summary"]["hybrid_rejection_rate"] == 0.0



def test_dense_baseline_error_does_not_score_negative_controls(fixture_cfg, monkeypatch):
    fixture_cfg.dense_enabled = True
    docs = load_corpus(fixture_cfg.notes_dir)
    calls = []

    docs[0]["content_sha256"] = "test-source-hash"

    def dense_query(query, cfg, topn, strict_index, docs):
        assert strict_index
        calls.append(query)
        if query == "negative":
            raise RuntimeError("synthetic index unavailable")
        return [{"key": docs[0]["key"], "content_sha256": docs[0]["content_sha256"]}]

    monkeypatch.setattr(eval_mod, "_dense_backend", lambda cfg: (dense_query, "available"))
    monkeypatch.setattr(eval_mod, "_generation_id", lambda cfg, docs: "a" * 64)
    result = eval_mod.run_eval(fixture_cfg, [("positive", docs[0]["key"]), ("negative", None)], docs=docs, k=1)
    assert calls == ["positive", "negative"]
    assert result["dense_status"] == "error"
    assert result["summary"]["dense_hit_rate"] is None
    assert result["summary"]["dense_rejection_rate"] is None
    assert all(row["dense_hit"] is None for row in result["rows"])


def test_cli_eval_json_reports_real_metrics(capsys):
    import json
    from atlas_recall.cli import main

    assert main(["eval", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["summary"]["n"] == 27
    assert data["summary"]["n_negative"] == 7
    assert data["dense_status"] == "disabled"
    assert data["summary"]["context_max_bytes"] > 0


def test_cli_eval_rejects_missing_explicit_expected(tmp_path, monkeypatch, capsys):
    import json
    from atlas_recall.cli import main
    from atlas_recall.config import save_config
    from atlas_recall import config as config_mod

    config_path = str(tmp_path / "config.json")
    monkeypatch.setattr(config_mod, "DEFAULT_CONFIG_PATH", config_path)
    save_config(Config(notes_dir=str(tmp_path)), path=config_path)
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps([{"query": "abc"}]), encoding="utf-8")
    assert main(["eval", "--labels", str(labels_path)]) == 2
    assert "explicit expected" in capsys.readouterr().err



def test_dense_baseline_scores_only_matching_source_hashes(fixture_cfg, monkeypatch):
    docs = load_corpus(fixture_cfg.notes_dir)
    docs[0]["content_sha256"] = "current"
    fixture_cfg.dense_enabled = True

    def backend(digest):
        def dense_query(query, cfg, topn, strict_index, docs):
            assert strict_index
            return [{"key": docs[0]["key"], "content_sha256": digest}]
        return dense_query

    labels = [("positive", docs[0]["key"])]
    monkeypatch.setattr(eval_mod, "_generation_id", lambda cfg, docs: "a" * 64)
    monkeypatch.setattr(eval_mod, "_dense_backend", lambda cfg: (backend("old"), "available"))
    stale = eval_mod.run_eval(fixture_cfg, labels, docs=docs)
    assert stale["dense_status"] == "error"
    assert stale["summary"]["dense_hit_rate"] is None
    monkeypatch.setattr(eval_mod, "_dense_backend", lambda cfg: (backend("current"), "available"))
    current = eval_mod.run_eval(fixture_cfg, labels, docs=docs)
    assert current["dense_status"] == "available"
    assert current["summary"]["dense_hit_rate"] == 1.0


def test_builtin_cli_eval_owns_and_cleans_its_synthetic_cache(monkeypatch, capsys):
    from atlas_recall import lexical_cache
    from atlas_recall.cli import main
    from pathlib import Path

    observed = []
    original = lexical_cache._private_db

    def record_db(root, *args, **kwargs):
        path = original(root, *args, **kwargs)
        observed.append((Path(root), path))
        return path

    def fail_if_user_cache(*args):
        raise AssertionError("built-in fixture tried to select a user cache")

    monkeypatch.setattr(lexical_cache, "default_corpus_dir", fail_if_user_cache)
    monkeypatch.setattr(lexical_cache, "_private_db", record_db)
    assert main(["eval", "--json"]) == 0
    capsys.readouterr()
    assert observed
    for root, path in observed:
        # Both source and index are owned by the same TemporaryDirectory.
        assert root.parent in path.parents
        assert not path.exists()
        assert not root.exists()


@pytest.mark.parametrize("change", ["added", "changed", "deleted"])
def test_dense_baseline_invalidates_incomplete_generation_before_queries(fixture_cfg, monkeypatch, change):
    from atlas_recall import dense
    from pathlib import Path

    fixture_cfg.dense_enabled = True
    old_docs = load_corpus(fixture_cfg.notes_dir)
    manifest = {doc["key"]: doc["content_sha256"] for doc in old_docs}
    first = Path(old_docs[0]["path"])
    if change == "added":
        (first.parent / "new-note.md").write_text("new note content", encoding="utf-8")
    elif change == "changed":
        first.write_text("modified note content", encoding="utf-8")
    else:
        first.unlink()

    validation_calls, query_calls = [], []

    def validate(cfg, docs):
        current = {doc["key"]: doc["content_sha256"] for doc in docs}
        validation_calls.append(current)
        if current != manifest:
            raise ValueError("corpus generation mismatch")
        return "a" * 64

    def query(*args, **kwargs):
        query_calls.append(args)
        # Returned hit could be fresh even though other notes are stale.
        doc = old_docs[1]
        return [{"key": doc["key"], "content_sha256": doc["content_sha256"]}]

    monkeypatch.setattr(dense, "ollama_reachable", lambda: True)
    monkeypatch.setattr(dense, "validate_generation", validate, raising=False)
    monkeypatch.setattr(dense, "query_dense", query)
    monkeypatch.setattr(eval_mod, "top_pointers", lambda *args, **kwargs: [])
    result = eval_mod.run_eval(fixture_cfg, [("query", old_docs[1]["key"])])

    assert len(validation_calls) == 1
    assert not query_calls
    assert result["dense_status"] == "unverified_generation"
    assert result["summary"]["dense_hit_rate"] is None


def test_dense_baseline_scores_verified_complete_generation(fixture_cfg, monkeypatch):
    from atlas_recall import dense

    fixture_cfg.dense_enabled = True
    original = load_corpus(fixture_cfg.notes_dir)
    generation = {doc["key"]: doc["content_sha256"] for doc in original}
    queries = []
    validations = []

    def validate(cfg, docs):
        revisions = {doc["key"]: doc["content_sha256"] for doc in docs}
        validations.append(revisions)
        assert revisions == generation
        return "a" * 64

    def query(text, cfg, topn, strict_index, docs):
        # Mirrors query_dense contract: verify generation before raw top-k.
        assert strict_index
        validate(cfg, docs)
        queries.append(text)
        target = original[0]
        return [{"key": target["key"], "content_sha256": target["content_sha256"]}]

    monkeypatch.setattr(dense, "ollama_reachable", lambda: True)
    monkeypatch.setattr(dense, "validate_generation", validate, raising=False)
    monkeypatch.setattr(dense, "query_dense", query)
    monkeypatch.setattr(eval_mod, "top_pointers", lambda *args, **kwargs: [])
    result = eval_mod.run_eval(fixture_cfg, [("positive", original[0]["key"]), ("negative", None)])

    assert len(validations) == 4  # upfront, both queries, final check
    assert queries == ["positive", "negative"]
    assert result["dense_status"] == "available"
    assert result["summary"]["dense_hit_rate"] == 1.0
    assert result["summary"]["dense_rejection_rate"] == 0.0


def test_dense_baseline_invalidates_corpus_drift_during_eval(fixture_cfg, monkeypatch):
    from atlas_recall import dense
    from pathlib import Path

    fixture_cfg.dense_enabled = True
    original = load_corpus(fixture_cfg.notes_dir)
    query_calls = []

    def query(text, cfg, topn, strict_index, docs):
        query_calls.append(text)
        target = original[0]
        return [{"key": target["key"], "content_sha256": target["content_sha256"]}]

    def mutate_during_actual_query(text, *args, **kwargs):
        if text == "second":
            (Path(fixture_cfg.notes_dir) / "added-mid-run.md").write_text("new content")
        return []

    monkeypatch.setattr(dense, "ollama_reachable", lambda: True)
    monkeypatch.setattr(dense, "validate_generation", lambda cfg, docs: "a" * 64, raising=False)
    monkeypatch.setattr(dense, "query_dense", query)
    monkeypatch.setattr(eval_mod, "top_pointers", mutate_during_actual_query)
    result = eval_mod.run_eval(
        fixture_cfg, [("first", original[0]["key"]), ("second", None)]
    )

    assert query_calls == ["first"]
    assert result["dense_status"] == "unverified_generation"
    assert result["summary"]["dense_hit_rate"] is None
    assert result["summary"]["dense_rejection_rate"] is None



def test_dense_baseline_discards_partial_rows_if_generation_changes_after_query(fixture_cfg, monkeypatch):
    from atlas_recall import dense

    fixture_cfg.dense_enabled = True
    original = load_corpus(fixture_cfg.notes_dir)
    checks = iter(["a" * 64, "b" * 64])

    def query(text, cfg, topn, strict_index, docs):
        target = original[0]
        return [{"key": target["key"], "content_sha256": target["content_sha256"]}]

    monkeypatch.setattr(dense, "ollama_reachable", lambda: True)
    monkeypatch.setattr(dense, "validate_generation", lambda cfg, docs: next(checks), raising=False)
    monkeypatch.setattr(dense, "query_dense", query)
    monkeypatch.setattr(eval_mod, "top_pointers", lambda *args, **kwargs: [])
    result = eval_mod.run_eval(fixture_cfg, [("query", original[0]["key"])])

    assert result["dense_status"] == "unverified_generation"
    assert result["summary"]["dense_hit_rate"] is None
    assert result["rows"][0]["dense"] == []
    assert result["rows"][0]["dense_ms"] is None
