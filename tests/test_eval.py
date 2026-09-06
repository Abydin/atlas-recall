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
            assert expected in known_names, f"label references unknown note {expected!r}"


def test_run_eval_reports_no_missing_labels(fixture_cfg):
    result = eval_mod.run_eval(fixture_cfg, LABELS, k=3)
    assert result["missing"] == []


def test_run_eval_hybrid_hits_every_positive_and_negative_label(fixture_cfg):
    """The whole point of shipping this fixture: hybrid (BM25, since dense
    is off here) should cleanly separate the labeled positives from the
    negative controls on a small, purpose-built corpus."""
    result = eval_mod.run_eval(fixture_cfg, LABELS, k=3)
    assert result["summary"]["hybrid_hit_rate"] == 1.0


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
