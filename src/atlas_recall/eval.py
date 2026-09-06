"""
`recall eval` -- a measurement harness over the SAME retrieval.py/corpus.py
this package ships, not a new subsystem bolted on the side. It exists
because the README makes an architectural claim (BM25-first lexical
retrieval, fused via RRF, beats a naive dense-only distance cutoff on a
small personal corpus) and, until this module, shipped no way for a reader
to check that claim against their own notes.

Two arms, ported near-verbatim from a private internal measurement script
(eval_recall.py) that had three:

  hybrid      -- retrieval.score_docs() + cfg.min_score, exactly the path
                 `recall query` uses (BM25 always, dense fused in via RRF
                 when cfg.dense_enabled and Ollama is reachable).
  dense-only  -- a naive baseline: dense.query_dense() ranked by raw
                 distance, top-k, no BM25, no RRF, no priority/recency
                 weighting. Degrades to an empty result set (never raises)
                 when dense isn't configured or Ollama isn't reachable --
                 the same degrade contract retrieval.py's `_dense_hits`
                 uses, so an unconfigured dense path shows up honestly as
                 "0 results" rather than crashing the eval run.

The third arm that internal script had, `eval_deterministic`, is intentionally
NOT here -- it measured an internal, hook-specific baseline (a MEMORY.md-index
concept this package has no equivalent of) and dropping it turns the report
into a clean two-way comparison.

Reproducibility ceiling (see README "Measuring retrieval quality on your
own notes" for the full statement): this harness lets you measure YOUR
OWN corpus's BM25/hybrid hit rate and precision, and the delta from
turning the dense path on. It does NOT reproduce the README's headline
16.1-vs-2.9 admits-per-query number -- that came from a separate offline
sweep across two embedding models, not from anything this harness runs.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

from .bm25 import build_index
from .config import Config
from .corpus import load_corpus
from .retrieval import score_docs

Label = Tuple[str, Optional[str]]


def materialize_fixture(dest_dir: str, notes: Dict[str, str]) -> str:
    """Write the built-in synthetic fixture's {filename: content} map to
    `dest_dir` and return it. Used to give `recall eval` (no --labels) a
    real, self-contained corpus to run against without ever touching the
    user's own configured notes_dir."""
    os.makedirs(dest_dir, exist_ok=True)
    for filename, content in notes.items():
        with open(os.path.join(dest_dir, filename), "w", encoding="utf-8") as fh:
            fh.write(content)
    return dest_dir


def precision_at_k(results: List[str], expected: Optional[str]) -> float:
    """Fraction of `results` that are the expected hit. For a negative
    control (expected is None), precision is "did we correctly return
    nothing" -- 1.0 if results is empty, else 0.0."""
    if expected is None:
        return 1.0 if not results else 0.0
    if not results:
        return 0.0
    hits = sum(1 for r in results if r == expected)
    return hits / len(results)


def hit_at_k(results: List[str], expected: Optional[str]) -> float:
    """1.0 if the expected name appears anywhere in `results` (or, for a
    negative control, if `results` is empty), else 0.0. Each label has at
    most one expected name, so this is really "hit@k" rather than a
    multi-relevant recall@k."""
    if expected is None:
        return 1.0 if not results else 0.0
    return 1.0 if expected in results else 0.0


def _dense_only_names(query: str, cfg: Config, docs_by_key: Dict[str, Dict], k: int) -> List[str]:
    """Naive dense-only baseline: raw distance ranking, top-k, no BM25, no
    RRF, no priority/recency weighting -- the thing the README's dense-only
    cutoff claim is contrasted against. Adapter over dense.query_dense():
    that function returns {key, name, path, distance} dicts keyed by the
    retrieval key, not the display name a label expects, so this resolves
    key -> the doc's actual `name` field via the loaded corpus (falling
    back to the hit's own `name` if the key isn't in this corpus, which
    shouldn't happen but shouldn't raise either).

    Never raises: chromadb absent, Ollama unreachable, or an empty/missing
    dense index all just mean "dense arm has nothing to say" -- reported
    as an empty result list, exactly like retrieval.py's own dense
    degrade path."""
    if not cfg.dense_enabled:
        return []
    try:
        from . import dense as dense_mod
    except ImportError:
        return []
    if not dense_mod.ollama_reachable():
        return []
    try:
        hits = dense_mod.query_dense(query, cfg, topn=k)
    except Exception:
        return []
    names = []
    for h in hits[:k]:
        doc = docs_by_key.get(h["key"])
        names.append(doc["name"] if doc else h.get("name", h["key"]))
    return names


def _hybrid_names(query: str, docs: List[Dict], cfg: Config, bm25, keys, k: int) -> List[str]:
    """The path `recall query` actually uses: BM25 always, dense fused in
    via RRF when configured/reachable, admission-gated by cfg.min_score
    (score_docs drops anything under the floor before this ever sees it)."""
    scored = score_docs(query, docs, cfg, bm25=bm25, keys=keys)
    return [doc["name"] for doc, _ in scored[:k]]


def run_eval(cfg: Config, labels: List[Label], docs: Optional[List[Dict]] = None, k: int = 3) -> Dict:
    """Run both arms over every (query, expected) pair. Returns
    {rows: [...], summary: {...}, missing: [...]}. `missing` lists any
    expected name in `labels` that isn't actually in the loaded corpus --
    a labeled set drifting out of sync with its corpus should be visible,
    not silently scored as a miss."""
    if docs is None:
        docs = load_corpus(cfg.notes_dir)
    docs_by_key = {d["key"]: d for d in docs}
    known_names = {d["name"] for d in docs}
    bm25, keys = build_index(docs)

    missing = sorted({name for _, name in labels if name and name not in known_names})

    rows = []
    for query, expected in labels:
        dense_res = _dense_only_names(query, cfg, docs_by_key, k)
        hybrid_res = _hybrid_names(query, docs, cfg, bm25, keys, k)
        rows.append({
            "query": query,
            "expected": expected,
            "dense": dense_res,
            "hybrid": hybrid_res,
            "dense_p": precision_at_k(dense_res, expected),
            "dense_hit": hit_at_k(dense_res, expected),
            "hybrid_p": precision_at_k(hybrid_res, expected),
            "hybrid_hit": hit_at_k(hybrid_res, expected),
        })

    n = len(rows) or 1
    summary = {
        "n": len(rows),
        "dense_precision": sum(r["dense_p"] for r in rows) / n,
        "dense_hit_rate": sum(r["dense_hit"] for r in rows) / n,
        "hybrid_precision": sum(r["hybrid_p"] for r in rows) / n,
        "hybrid_hit_rate": sum(r["hybrid_hit"] for r in rows) / n,
    }
    return {"rows": rows, "summary": summary, "missing": missing}


def format_report(result: Dict, k: int, source: str) -> str:
    rows = result["rows"]
    summary = result["summary"]
    lines = [f"recall eval -- corpus: {source}  (k={k}, n={summary['n']} labeled queries)", ""]

    if result["missing"]:
        lines.append("WARNING -- expected names not found in this corpus (labels out of sync):")
        for name in result["missing"]:
            lines.append(f"  {name}")
        lines.append("")

    lines.append(f"{'query':<58} {'expected':<40} {'dense@k':<8} {'hybrid@k':<8}")
    lines.append("-" * 118)
    for r in rows:
        expected = r["expected"] or "(none)"
        d_mark = "HIT" if r["dense_hit"] else "miss"
        h_mark = "HIT" if r["hybrid_hit"] else "miss"
        lines.append(f"{r['query']:<58} {expected:<40} {d_mark:<8} {h_mark:<8}")

    lines.append("")
    lines.append(f"dense-only  (raw top-k by distance, no cutoff, no fusion)  precision@{k}={summary['dense_precision']:.2%}  hit@{k}={summary['dense_hit_rate']:.2%}")
    lines.append(f"hybrid RRF  (this package's default)  precision@{k}={summary['hybrid_precision']:.2%}  hit@{k}={summary['hybrid_hit_rate']:.2%}")
    lines.append("")
    if rows and all(not r["dense"] for r in rows):
        lines.append(
            "dense-only arm returned nothing for every query -- dense retrieval isn't "
            "configured/reachable for this corpus (needs `recall index --dense`, the "
            "`[dense]` extra, and a running Ollama). The hybrid numbers above are this "
            "package's real BM25-only behavior on this corpus."
        )
    lines.append(
        "This number is NOT the README's 16.1-vs-2.9 admits-per-query headline -- that "
        "came from an offline cutoff sweep across two embedding models, not from this "
        "harness. See the README's \"Measuring retrieval quality on your own notes\" "
        "section for what this run does and doesn't prove."
    )
    return "\n".join(lines)
