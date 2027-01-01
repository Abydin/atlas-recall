"""Evaluate the actual retrieval bundle, not just its intermediate scores.

A label may contain one or several relevant note identifiers (relative path
keys are preferred), or no relevant notes (a negative control). Positive
quality and negative rejection are scored separately. The optional dense-only
baseline is not scored when unavailable. Latency and context bytes are measured
on the same top_pointers/format_pointer_block path as the CLI query. No notes
are modified by the lexical evaluation.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

from .config import Config
from .corpus import load_corpus
from .retrieval import format_pointer_block, top_pointers

Expected = Optional[Union[str, Sequence[str]]]
Label = Tuple[str, Expected]


def materialize_fixture(dest_dir: str, notes: Dict[str, str]) -> str:
    """Write synthetic fixture notes so a default benchmark never uses personal notes."""
    os.makedirs(dest_dir, exist_ok=True)
    for filename, content in notes.items():
        with open(os.path.join(dest_dir, filename), "w", encoding="utf-8") as fh:
            fh.write(content)
    return dest_dir


def parse_labels(raw) -> List[Label]:
    """Validate a JSON label file. Do not infer an omitted expected field as negative."""
    if not isinstance(raw, list) or not raw:
        raise ValueError("labels must be a nonempty JSON array")
    labels = []
    for i, item in enumerate(raw, start=1):
        if (not isinstance(item, dict) or not isinstance(item.get("query"), str)
                or not item["query"].strip() or "expected" not in item):
            raise ValueError(f"label {i} requires a nonempty query and explicit expected field")
        expected = item["expected"]
        if expected is not None and not (
            isinstance(expected, str) and expected.strip()
            or isinstance(expected, list) and all(
                isinstance(key, str) and key.strip() for key in expected
            )
        ):
            raise ValueError(f"label {i}: expected must be a note key, list of keys, or null")
        labels.append((item["query"], expected))
    return labels


def _expected_set(expected: Expected) -> Set[str]:
    if expected is None:
        return set()
    if isinstance(expected, str):
        return {expected}
    return set(expected)


def precision_at_k(results: List[str], expected: Expected) -> float:
    """Fraction of distinct delivered note IDs that are relevant.

    The negative-control compatibility convention is 1 for an empty result,
    0 otherwise. run_eval reports rejection separately, not in positive
    precision. Results may include graph expansions beyond the top-k limit.
    """
    expected_set = _expected_set(expected)
    if not expected_set:
        return float(not results)
    result_set = set(results)
    if not result_set:
        return 0.0
    return len(result_set & expected_set) / len(result_set)


def recall_at_k(results: List[str], expected: Expected) -> float:
    """Fraction of relevant note IDs delivered; negatives use the same convention."""
    expected_set = _expected_set(expected)
    if not expected_set:
        return float(not results)
    return len(set(results) & expected_set) / len(expected_set)


def hit_at_k(results: List[str], expected: Expected) -> float:
    """At least one relevant note delivered; negatives are scored as correct rejection."""
    expected_set = _expected_set(expected)
    if not expected_set:
        return float(not results)
    return float(bool(set(results) & expected_set))


def _dense_backend(cfg: Config):
    """Return an explicitly available backend or a status, never a pretend baseline."""
    if not cfg.dense_enabled:
        return None, "disabled"
    try:
        from . import dense as dense_mod
        if not dense_mod.ollama_reachable():
            return None, "unavailable"
    except Exception:
        return None, "unavailable"
    return dense_mod.query_dense, "available"


def _generation_id(cfg: Config, docs: List[Dict]) -> str:
    """Verify the complete dense generation, not just a query's top hits."""
    from . import dense as dense_mod

    generation = dense_mod.validate_generation(cfg, docs)
    if (not isinstance(generation, str) or len(generation) != 64
            or any(char not in "0123456789abcdef" for char in generation)):
        raise ValueError("dense generation identity is not verified")
    return generation


def _source_revisions(docs: List[Dict]):
    """Snapshot all eligible note keys and revisions for benchmark stability."""
    return {doc["key"]: doc.get("content_sha256") for doc in docs}


def _resolve_expected(expected: Expected, known_keys, by_name):
    """Resolve stable keys first, then unique legacy display names.

    Ambiguous and missing labels invalidate the row rather than silently
    awarding/withholding credit for an unresolvable ground truth.
    """
    keys, missing, ambiguous = set(), set(), set()
    for value in _expected_set(expected):
        if value in known_keys:
            keys.add(value)
        elif len(by_name.get(value, [])) == 1:
            keys.add(by_name[value][0])
        elif value in by_name:
            ambiguous.add(value)
        else:
            missing.add(value)
    return sorted(keys), missing, ambiguous


def _mean(values):
    return sum(values) / len(values) if values else None


def _percentile(values, fraction):
    """Linear interpolation across observed samples, no external dependency."""
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * fraction
    lower, upper = math.floor(rank), math.ceil(rank)
    return ordered[lower] + (rank - lower) * (ordered[upper] - ordered[lower])


def run_eval(cfg: Config, labels: List[Label], docs: Optional[List[Dict]] = None,
             k: int = 3, *, cache_parent=None) -> Dict:
    """Evaluate delivered note IDs, actual rendered context bytes and latency.

    By default every timed actual query loads the corpus, retrieves pointers,
    and renders the returned context just as the CLI query does. If explicit
    docs are supplied (for a synthetic/in-memory test), timings exclude reads.
    CLI process startup, hook-specific rules, and downstream model calls are
    excluded. One label-resolving corpus read occurs before timing.
    """
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")
    query_cfg = replace(cfg, top_k=k)
    label_docs = load_corpus(cfg.notes_dir) if docs is None else docs
    known_keys = {d["key"] for d in label_docs}
    by_name = {}
    for d in label_docs:
        by_name.setdefault(d["name"], []).append(d["key"])
    now = time.time()
    dense_query, dense_status = _dense_backend(query_cfg)
    initial_revisions = _source_revisions(label_docs)
    generation = None
    if dense_query is not None:
        try:
            generation = _generation_id(query_cfg, label_docs)
        except Exception:
            # A fresh-looking top hit cannot prove the rest of the corpus is
            # indexed. Refuse this baseline before running a single label.
            dense_query, dense_status = None, "unverified_generation"

    rows = []
    missing, ambiguous = set(), set()
    for query, expected in labels:
        expected_keys, row_missing, row_ambiguous = _resolve_expected(expected, known_keys, by_name)
        missing.update(row_missing)
        ambiguous.update(row_ambiguous)
        valid = not row_missing and not row_ambiguous
        positive = bool(expected_keys)

        # Time the actual top_pointers + formatter path (not an intermediate score array).
        start = time.perf_counter()
        pointers = top_pointers(query, query_cfg, docs=docs, now=now,
                                cache_parent=cache_parent)
        rendered = format_pointer_block(pointers)
        elapsed_ms = (time.perf_counter() - start) * 1000
        hybrid_res = [p["key"] for p in pointers]

        dense_res, dense_ms = [], None
        if dense_query is not None:
            start = time.perf_counter()
            current_docs = load_corpus(cfg.notes_dir) if docs is None else docs
            digests = _source_revisions(current_docs)
            if digests != initial_revisions:
                # A changed corpus halfway through cannot support a fair dense
                # comparison, even if returned hits happen to be unchanged.
                dense_query, dense_status = None, "unverified_generation"
            else:
                try:
                    # query_dense verifies the complete generation again before
                    # the embedding query, against the same current snapshot.
                    hits = dense_query(query, query_cfg, topn=k, strict_index=True,
                                       docs=current_docs)[:k]
                    if not hits or any(
                        not digests.get(h.get("key")) or
                        h.get("content_sha256") != digests[h["key"]]
                        for h in hits
                    ):
                        raise ValueError("unverified dense index")
                    dense_res = [h["key"] for h in hits]
                    dense_ms = (time.perf_counter() - start) * 1000
                except Exception:
                    # An absent/broken index is not a correct rejection. Disable
                    # the whole baseline so aggregate comparisons use one corpus.
                    dense_query, dense_status = None, "error"

        row = {
            "query": query, "expected": expected, "expected_keys": expected_keys,
            "label_valid": valid, "positive": positive,
            "dense": dense_res, "hybrid": hybrid_res,
            "dense_ms": dense_ms, "hybrid_ms": elapsed_ms,
            "context_bytes": len(rendered.encode("utf-8")),
        }
        for name, results, available in (
            ("hybrid", hybrid_res, True), ("dense", dense_res, dense_ms is not None)
        ):
            row[f"{name}_p"] = precision_at_k(results, expected_keys) if valid and positive and available else None
            row[f"{name}_recall"] = recall_at_k(results, expected_keys) if valid and positive and available else None
            row[f"{name}_hit"] = hit_at_k(results, expected_keys) if valid and positive and available else None
            row[f"{name}_rejection"] = float(not results) if valid and not positive and available else None
        rows.append(row)

    if dense_status == "available":
        try:
            final_docs = load_corpus(cfg.notes_dir) if docs is None else docs
            if (_source_revisions(final_docs) != initial_revisions
                    or _generation_id(query_cfg, final_docs) != generation):
                dense_status = "unverified_generation"
        except Exception:
            dense_status = "unverified_generation"

    if dense_status != "available":
        for row in rows:
            # Do not present even partial baseline results as a valid comparison.
            row["dense"], row["dense_ms"] = [], None
            for name in ("p", "recall", "hit", "rejection"):
                row[f"dense_{name}"] = None

    valid_rows = [row for row in rows if row["label_valid"]]
    summary = {
        "n": len(rows), "n_valid": len(valid_rows),
        "n_positive": sum(row["positive"] for row in valid_rows),
        "n_negative": sum(not row["positive"] for row in valid_rows),
    }
    for arm in ("hybrid", "dense"):
        for metric, field in (
            ("precision", "p"), ("recall", "recall"),
            ("hit_rate", "hit"), ("rejection_rate", "rejection"),
        ):
            summary[f"{arm}_{metric}"] = _mean(
                [row[f"{arm}_{field}"] for row in valid_rows if row[f"{arm}_{field}"] is not None]
            )
    latency = [row["hybrid_ms"] for row in rows]
    sizes = [row["context_bytes"] for row in rows]
    summary.update(
        hybrid_p50_ms=_percentile(latency, 0.50),
        hybrid_p95_ms=_percentile(latency, 0.95),
        context_p50_bytes=_percentile(sizes, 0.50),
        context_p95_bytes=_percentile(sizes, 0.95),
        context_max_bytes=max(sizes, default=0),
        hybrid_max_returned=max((len(row["hybrid"]) for row in rows), default=0),
    )
    return {
        "rows": rows, "summary": summary, "missing": sorted(missing), "ambiguous": sorted(ambiguous),
        "dense_status": dense_status,
        "timing_scope": "corpus read + retrieval + render" if docs is None else "in-memory retrieval + render",
    }


def _pct(value):
    return "N/A" if value is None else f"{value:.2%}"


def _mark(row, arm):
    if not row["label_valid"]:
        return "INVALID"
    value = row[f"{arm}_hit"] if row["positive"] else row[f"{arm}_rejection"]
    if value is None:
        return "N/A"
    if row["positive"]:
        return "HIT" if value else "miss"
    return "EMPTY" if value else "FALSE+"


def _short(text, width):
    text = str(text).replace("\n", " ").replace("\r", " ")
    return text if len(text) <= width else text[:width - 1] + "…"


def format_report(result: Dict, k: int, source: str) -> str:
    rows = result["rows"]
    summary = result["summary"]
    lines = [f"recall eval -- corpus: {source}  (k={k}, n={summary['n']} labeled queries)", ""]
    if result["missing"]:
        lines.append("WARNING -- missing note IDs (excluded labels): " + ", ".join(result["missing"]))
    if result["ambiguous"]:
        lines.append("WARNING -- ambiguous display names; use path keys (excluded labels): " + ", ".join(result["ambiguous"]))
    lines += [
        f"Valid labels: {summary['n_valid']} ({summary['n_positive']} positive, {summary['n_negative']} negative controls)",
        f"{'query':<58} {'expected':<40} {'dense':<8} {'actual':<8}",
        "-" * 118,
    ]
    for row in rows:
        expected = ", ".join(sorted(_expected_set(row["expected"]))) or "(none)"
        lines.append(f"{_short(row['query'],58):<58} {_short(expected,40):<40} {_mark(row,'dense'):<8} {_mark(row,'hybrid'):<8}")
    lines += ["", "Positive labels only; precision/recall cover the delivered bundle."]
    for arm, label in (("dense", "dense-only raw top-k"), ("hybrid", "actual recall query (hybrid RRF)")):
        lines.append(
            f"{label}: precision={_pct(summary[f'{arm}_precision'])} "
            f"recall={_pct(summary[f'{arm}_recall'])} "
            f"hit={_pct(summary[f'{arm}_hit_rate'])}; "
            f"negative rejection={_pct(summary[f'{arm}_rejection_rate'])}"
        )
    if result["dense_status"] != "available":
        lines.append(f"Dense-only baseline: N/A ({result['dense_status']}); not treated as an empty successful retrieval.")
    if rows:
        lines += [
            f"Actual query latency ({result['timing_scope']}): p50={summary['hybrid_p50_ms']:.2f} ms, "
            f"p95={summary['hybrid_p95_ms']:.2f} ms (excludes CLI startup and hook-only rules).",
            f"Rendered context: p50={summary['context_p50_bytes']:.0f} bytes, "
            f"p95={summary['context_p95_bytes']:.0f} bytes, max={summary['context_max_bytes']} bytes; "
            f"max returned notes={summary['hybrid_max_returned']} (includes linked extras).",
        ]
    lines += [
        "Fixture results are not a general benchmark, and do not reproduce the historical "
        "16.1-vs-2.9 dense-cutoff sweep. Compare on your own labeled corpus.",
    ]
    return "\n".join(lines)
