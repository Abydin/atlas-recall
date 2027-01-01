"""Bounded local retrieval: evidence-gated BM25, optional dense RRF,
recency decay, then a small priority tiebreak. Markdown is authoritative.
"""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from .bm25 import build_index, query_terms, rank as bm25_rank
from .config import Config
from .corpus import load_corpus, wikilinks

RRF_K = 60
BM25_TOPN = 15
DENSE_TOPN = 15
RECENCY_FLOOR = 0.6
WIKILINK_MAX_EXTRA = 2
MAX_POINTERS = 15
MAX_CONTEXT_BYTES = 12_000
MAX_NOTE_BYTES = 1_600
MAX_FIELD_BYTES = 512
MAX_PATH_BYTES = 1_024
TRUNCATION = "\n[truncated; open the source note for the full text]"
PRIORITY_WEIGHT = {"hard-rule": 1.20, "high": 1.10, "normal": 1.0}


def clamp_count(value, maximum, default=0):
    return max(0, min(value, maximum)) if type(value) is int else default


def bounded_text(text, budget, marker=TRUNCATION):
    """UTF-8 byte budget, not a tokenizer estimate; explicit truncation."""
    if budget <= 0:
        return ""
    text = str(text or "")
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= budget:
        return text
    suffix = marker.encode("utf-8")
    if len(suffix) >= budget:
        return raw[:budget].decode("utf-8", errors="ignore")
    return raw[:budget - len(suffix)].decode("utf-8", errors="ignore") + marker


def rrf_fuse(*ranked_lists: List[str], k: int = RRF_K) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for ranked in ranked_lists:
        for i, key in enumerate(dict.fromkeys(ranked), start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + i)
    return scores


def recency_decay(mtime: float, halflife_days: float, now: Optional[float] = None) -> float:
    now = time.time() if now is None else now
    if not isinstance(halflife_days, (int, float)) or not math.isfinite(halflife_days) or halflife_days <= 0:
        halflife_days = 365.0
    age_days = max(0.0, (now - mtime) / 86400.0)
    return max(RECENCY_FLOOR, 0.5 ** (age_days / halflife_days))


def _dense_hits(query: str, cfg: Config, topn: int, docs: List[Dict]) -> List[str]:
    """Optional semantic matches are admitted only for current source
    revisions, with a configured finite distance ceiling. Old dense indexes
    are safely ignored until rebuilt using the new metadata format."""
    if not cfg.dense_enabled:
        return []
    try:
        from . import dense as dense_mod
        if not dense_mod.ollama_reachable():
            return []
        hits = dense_mod.query_dense(query, cfg, topn=topn, docs=docs, strict_index=True)
        current = {d["key"]: d.get("content_sha256") for d in docs}
        maximum = float(cfg.dense_dist_max)
        if not math.isfinite(maximum) or not 0 <= maximum <= 2:
            return []
        return [h["key"] for h in hits
                if current.get(h.get("key"))
                and current[h["key"]] == h.get("content_sha256")
                and math.isfinite(h["distance"])
                and 0 <= h["distance"] <= maximum]
    except Exception:
        return []


def score_docs(query: str, docs: List[Dict], cfg: Config, bm25=None,
               keys=None, now: Optional[float] = None) -> List[Tuple[Dict, float]]:
    """First require lexical evidence or a current dense distance hit,
    then rank. RRF alone must never establish admission."""
    if not query_terms(query):
        return []
    if bm25 is None or keys is None:
        bm25, keys = build_index(docs)
    bm25_hits = bm25_rank(query, bm25, keys, topn=BM25_TOPN, strict=True)
    dense_hits = _dense_hits(query, cfg, DENSE_TOPN, docs)
    fused = rrf_fuse(bm25_hits, dense_hits)
    lexical_keys, dense_keys = set(bm25_hits), set(dense_hits)
    by_key = {d["key"]: d for d in docs}
    floor = cfg.min_score
    if not isinstance(floor, (float, int)) or not math.isfinite(floor) or floor < 0:
        floor = 0.01
    scored = []
    for key, rrf_score in fused.items():
        doc = by_key.get(key)
        if doc is None or doc.get("superseded_by"):
            continue
        admission_score = rrf_score * recency_decay(doc["mtime"], cfg.recency_halflife_days, now=now)
        if admission_score < floor:
            continue
        final_score = admission_score * PRIORITY_WEIGHT.get(doc["priority"], 1.0)
        if key in lexical_keys and key in dense_keys:
            why = "BM25 + dense semantic retrieval (RRF fusion)"
        elif key in lexical_keys:
            why = "BM25 lexical retrieval"
        else:
            why = "dense semantic retrieval"
        # The provenance belongs to this query result, not the source
        # note or persistent cache metadata. Keep the (doc, score) API.
        scored.append(({**doc, "why": why}, final_score))
    scored.sort(key=lambda t: (-t[1], t[0]["key"]))
    return scored


def _pick_pointers(scored, cfg, hydrate=lambda doc: doc, all_docs=None):
    top_k = clamp_count(cfg.top_k, MAX_POINTERS)
    if top_k == 0:
        return []
    by_key = {d["key"]: d for d, _ in scored}
    by_name = defaultdict(list)
    for doc in all_docs if all_docs is not None else (d for d, _ in scored):
        by_name[doc["name"]].append(doc)
    result, seen_keys, hydrated = [], set(), []
    for doc, score in scored:
        if len(result) >= top_k:
            break
        actual = hydrate(doc)
        if actual is None:
            continue
        result.append({**actual, "why": doc.get("why", "ranked retrieval"), "score": score})
        seen_keys.add(actual["key"])
        hydrated.append(actual)
    extra = 0
    for doc in hydrated:
        for link in sorted(wikilinks(doc["body"])):
            if extra >= WIKILINK_MAX_EXTRA or len(result) >= MAX_POINTERS:
                break
            # Only independently admitted candidates. A bare name is
            # ambiguous if it refers to multiple notes; do not guess.
            neighbor = by_key.get(link)
            if link in by_name and len(by_name[link]) > 1 and "/" not in link:
                continue
            if neighbor is None and len(by_name.get(link, [])) == 1:
                neighbor = by_key.get(by_name[link][0]["key"])
            if neighbor is None or neighbor["key"] in seen_keys:
                continue
            if neighbor["priority"] not in ("hard-rule", "high"):
                continue
            actual = hydrate(neighbor)
            if actual is None:
                continue
            why = f"wikilink from {doc['key']}; independently admitted by {neighbor.get('why', 'retrieval')}"
            result.append({**actual, "why": why, "score": 0.0})
            seen_keys.add(actual["key"])
            extra += 1
    return public_pointers(result)


def top_pointers(query: str, cfg: Config, docs: Optional[List[Dict]] = None,
                 now: Optional[float] = None, *, cache_parent=None) -> List[Dict]:
    """Return bounded pointers. Live queries reuse a local incremental
    lexical cache; explicit docs use an in-memory index (evaluation/tests).
    Cache corruption, contention, readonly storage or absence must not
    break safe direct retrieval or return stale cached content."""
    if not query_terms(query) or not clamp_count(cfg.top_k, MAX_POINTERS):
        return []
    if docs is None:
        try:
            from .lexical_cache import LexicalCache
            with LexicalCache(cfg, cache_parent=cache_parent) as cache:
                metadata = cache.metadata()
                scored = score_docs(query, metadata, cfg, bm25=cache,
                                    keys=[d["key"] for d in metadata], now=now)
                return _pick_pointers(scored, cfg, hydrate=cache.hydrate, all_docs=metadata)
        except Exception:
            # The direct loader uses the same filesystem boundary checks;
            # do not open a stale database or bypass containment on error.
            docs = load_corpus(cfg.notes_dir)
    if not docs:
        return []
    bm25, keys = build_index(docs)
    scored = score_docs(query, docs, cfg, bm25=bm25, keys=keys, now=now)
    return _pick_pointers(scored, cfg, all_docs=docs)


def public_pointers(pointers: List[Dict], max_bytes: int = MAX_CONTEXT_BYTES) -> List[Dict]:
    """Safe pointer records for JSON/MCP. Never expose tokens_text, raw
    unbounded note bodies, cache fingerprints, or internal metadata."""
    result = []
    # Reserve room for {"pointers":...} and normal serialization overhead.
    budget = min(MAX_CONTEXT_BYTES, max(0, max_bytes)) - 32
    for p in pointers[:MAX_POINTERS]:
        key, path = str(p["key"]), str(p["path"])
        if any(len(x.encode("utf-8", errors="replace")) > MAX_PATH_BYTES for x in (key, path)):
            continue  # never truncate path identity into a different note
        record = {
            "key": key, "id": key, "name": bounded_text(p["name"], MAX_FIELD_BYTES),
            "path": path, "priority": p["priority"],
            "description": bounded_text(p.get("description", ""), MAX_FIELD_BYTES),
            "why": bounded_text(p.get("why", ""), MAX_FIELD_BYTES),
            "score": p.get("score", 0.0),
        }
        body = p.get("body", "")
        if p["priority"] in ("hard-rule", "high"):
            record["body"] = bounded_text(body, MAX_NOTE_BYTES)
            record["body_truncated"] = (p.get("body_truncated", False) or record["body"] != body)
        elif not record["description"] and body:
            record["description"] = bounded_text(body.splitlines()[0], 160)
        if len(json.dumps(result + [record], ensure_ascii=True).encode()) > budget:
            break
        result.append(record)
    return result


def format_pointer_block(pointers: List[Dict], max_bytes: int = MAX_CONTEXT_BYTES) -> str:
    """Render whole bounded records within a total UTF-8 byte budget."""
    budget = min(MAX_CONTEXT_BYTES, max(0, max_bytes))
    if not pointers or not budget:
        return ""
    header = "== LIKELY-RELEVANT NOTES (open source before acting) =="
    if len(header.encode()) >= budget:
        return ""
    lines = [header]
    for p in public_pointers(pointers):
        # Newline separators and note body count against the shared budget.
        prefix = f"{p['name']} -- {p['path']} -- {p['why']}"
        if p["priority"] in ("hard-rule", "high") and p.get("body"):
            entry = prefix + "\n  BODY EXCERPT: " + p["body"]
        else:
            entry = f"{prefix} -- {p['description']}"
        if len("\n".join(lines + [entry]).encode("utf-8")) > budget:
            break
        lines.append(entry)
    return "\n".join(lines) if len(lines) > 1 else ""
