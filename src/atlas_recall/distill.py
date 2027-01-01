"""
Propose-only memory curation.

An agent (or a person) proposes ADD/UPDATE operations on the notes corpus
as JSON; this module turns those candidates into a reviewable list of
proposed ops -- clean slugs, type classification, an advisory near-
duplicate warning. It never writes to the corpus itself. Nothing here is
allowed to touch a file; `recall distill-apply` is the separate, explicit,
human-gated step that actually writes, and it asks before every single
write.

That split is the trust story: proposals themselves never modify notes.

Dedup degrade path: near-duplicate detection tries dense (semantic) recall
first when it's configured and available, and falls back to BM25 lexical
overlap when it isn't -- never a hard crash. Advisory either way: it only
ever decorates an ADD card with "you might mean this existing note", it
never controls whether something becomes an ADD or an UPDATE. That control
is explicit only -- a candidate opts into UPDATE by naming its target.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

from .bm25 import build_index, rank as bm25_rank
from .config import Config
from .corpus import load_corpus, safe_root, read_note

VALID_TYPES = ("feedback", "project", "user", "reference")

FEEDBACK_KEYWORDS = ["rule", "lesson", "don't", "always", "never", "when", "pattern"]
PROJECT_KEYWORDS = ["project", "status", "planning", "state", "progress"]
USER_KEYWORDS = ["preference", "schedule", "routine", "setting"]


def classify_type(name: str, description: str, body: str) -> str:
    text = f"{name} {description} {body}".lower()
    feedback_hits = sum(1 for kw in FEEDBACK_KEYWORDS if kw in text)
    project_hits = sum(1 for kw in PROJECT_KEYWORDS if kw in text)
    user_hits = sum(1 for kw in USER_KEYWORDS if kw in text)

    if "feedback" in name or "lesson" in name or feedback_hits > project_hits + user_hits:
        return "feedback"
    if "project" in name or project_hits > feedback_hits + user_hits:
        return "project"
    if "routine" in name or "schedule" in name or user_hits > feedback_hits + project_hits:
        return "user"
    return "reference"


def clean_slug(text: str) -> str:
    """Turn a candidate name (possibly dirty: list markers, numbers, bold,
    underscores) into a clean kebab slug. Never returns empty."""
    s = (text or "").strip().lower()
    s = s.replace("**", "").replace("*", "").replace("`", "")
    s = re.sub(r"^[\s\d.)\](_\-*#>+:]+", "", s)
    s = re.sub(r"[^a-z0-9]+", "-", s)
    s = re.sub(r"-{2,}", "-", s).strip("-")
    return s[:60].rstrip("-") or "memory"


# ---------------------------------------------------------------------------
# Dedup: dense-first, BM25-or-nothing degrade
# ---------------------------------------------------------------------------
def find_duplicates(query: str, cfg: Config, docs: Optional[List[Dict]] = None, k: int = 3) -> List[Dict]:
    """Return near-duplicate candidates: [{name, description, path, type,
    distance_or_score}]. Tries dense recall first (if configured and
    reachable); degrades to BM25 lexical overlap; degrades to [] (silently
    proposing ADD) if even that finds nothing. Never raises."""
    if docs is None:
        docs = load_corpus(cfg.notes_dir)

    # Only current, non-superseded source identities are candidates.
    docs = [doc for doc in docs if not doc.get("superseded_by")]
    by_key = {d["key"]: d for d in docs}
    try:
        root = safe_root(cfg.notes_dir)
    except (OSError, ValueError):
        return []

    def current_source(doc):
        try:
            now = read_note(Path(doc["path"]), root)
        except (OSError, ValueError, KeyError):
            return None
        if (now["key"] == doc["key"] and not now.get("superseded_by")
                and doc.get("content_sha256")
                and now["content_sha256"] == doc["content_sha256"]):
            return now
        return None

    if cfg.dense_enabled:
        try:
            from . import dense as dense_mod
            if dense_mod.ollama_reachable():
                hits = dense_mod.query_dense(query, cfg, topn=k, strict_index=True)
                out = []
                seen = set()
                for h in hits:
                    d = by_key.get(h.get("key"))
                    digest = h.get("content_sha256")
                    distance = h.get("distance")
                    if (not d or d["key"] in seen or not isinstance(digest, str)
                            or not digest or digest != d.get("content_sha256")
                            or isinstance(distance, bool) or not isinstance(distance, (int, float))
                            or not math.isfinite(distance) or not 0 <= distance <= cfg.dense_dist_max):
                        continue
                    # Chroma metadata is never a returned source path, title,
                    # description or identity. Hydrate only current corpus data.
                    d = current_source(d)
                    if d is None:
                        continue
                    seen.add(d["key"])
                    out.append({
                        "name": d["name"], "description": d["description"], "path": d["path"],
                        "priority": d.get("priority", "normal"), "distance": distance,
                    })
                    if len(out) >= k:
                        break
                if out:
                    return out
        except Exception as e:
            print(f"[distill] WARN: dense dedup unavailable ({type(e).__name__}) -- degrading to BM25",
                  file=sys.stderr)

    # BM25-or-nothing degrade path.
    bm25, keys = build_index(docs)
    hit_keys = bm25_rank(query, bm25, keys, topn=k)
    by_key = {d["key"]: d for d in docs}
    out = []
    for key in hit_keys:
        d = by_key.get(key)
        d = current_source(d) if d else None
        if not d:
            continue
        out.append({
            "name": d["name"], "description": d["description"], "path": d["path"],
            "priority": d.get("priority", "normal"), "distance": None,
        })
    return out


def match_update_target(identifier: str, docs: List[Dict], *, key_only: bool = False) -> Optional[Dict]:
    """Resolve a stable key or an unambiguous bare key/display name.

    A path-qualified key (or an explicit matched_memory.key on an existing
    proposal) is resolved as a key only. Otherwise a bare identifier must
    name exactly one destination across BOTH namespaces; a note whose
    name equals its own key is just one destination.
    """
    if not isinstance(identifier, str) or not identifier:
        return None
    key_only = key_only or "/" in identifier
    matches = {d["key"]: d for d in docs
               if d["key"] == identifier or (not key_only and d["name"] == identifier)}
    return next(iter(matches.values())) if len(matches) == 1 else None


def resolve_update_target(updates_name: str, cfg: Config, docs: List[Dict]) -> Optional[Dict]:
    """Resolve an explicit exact name or path-relative key; reject ambiguity."""
    note = match_update_target(updates_name, docs)
    if note is None:
        return None
    return {"key": note["key"], "name": note["name"], "path": note["path"],
            "description": note["description"], "priority": note["priority"],
            "content_sha256": note["content_sha256"]}


def propose_op(op, name, description, body, mtype, matched_memory=None, distance=None) -> Dict:
    return {
        "op": op, "name": name, "type": mtype, "description": description, "body": body,
        "matched_memory": matched_memory, "distance": distance,
    }


def distill(candidates: List[Dict], cfg: Config, verbose: bool = False) -> List[Dict]:
    """Turn author-supplied candidate memories into proposed ops (ADD/UPDATE).
    Each candidate: {name?, type?, description, body, updates?}. `body` is
    passed through verbatim -- never truncated, never mangled. An empty
    body is a hard error (stderr + skip)."""
    docs = load_corpus(cfg.notes_dir)
    ops = []
    seen_add_slugs: Dict[str, int] = {}

    for i, cand in enumerate(candidates):
        if not isinstance(cand, dict):
            print(f"[distill] SKIP candidate #{i}: not an object", file=sys.stderr)
            continue

        if any(cand.get(field) is not None and not isinstance(cand.get(field), str)
               for field in ("name", "description", "body", "updates")):
            print(f"[distill] SKIP candidate #{i}: invalid string fields", file=sys.stderr)
            continue
        raw_name = (cand.get("name") or "").strip()
        description = (cand.get("description") or "").strip()
        body = cand.get("body") or ""

        if not body.strip():
            label = raw_name or description or f"#{i}"
            print(f"[distill] SKIP {label!r}: empty body -- candidates must "
                  f"arrive with the full body text authored", file=sys.stderr)
            continue

        query = description or raw_name
        matches = find_duplicates(query, cfg, docs=docs, k=3)
        nearest = matches[0] if matches else None

        updates_name = (cand.get("updates") or "").strip()
        if updates_name:
            target = resolve_update_target(updates_name, cfg, docs)
            if target is None:
                label = raw_name or description or f"#{i}"
                print(f"[distill] SKIP {label!r}: updates target {updates_name!r} not "
                      f"found or ambiguous -- never silently falls back to ADD", file=sys.stderr)
                continue
            op_kind = "UPDATE"
            matched_memory = target
            name = clean_slug(raw_name or description)
            distance = None  # explicit opt-in, not proximity-driven
        else:
            op_kind = "ADD"
            matched_memory = nearest
            distance = nearest["distance"] if nearest else None
            name = clean_slug(raw_name or description)
            if name in seen_add_slugs:
                seen_add_slugs[name] += 1
                name = f"{name}-{seen_add_slugs[name]}"
            else:
                seen_add_slugs[name] = 1

        mtype = cand.get("type")
        if mtype not in VALID_TYPES:
            mtype = classify_type(name, description, body)

        ops.append(propose_op(op_kind, name, description, body, mtype, matched_memory, distance))
        if verbose:
            print(f"[distill] {op_kind} {name!r} (type={mtype})", file=sys.stderr)

    return ops
