"""
MCP server surface for atlas-recall: the same retrieval + knowledge-graph
engine cli.py drives, exposed as MCP tools over stdio so any MCP-capable
client (Claude Desktop, Cursor, Windsurf, Cline, Zed, Codex CLI) can call
it natively -- no shelling out to `recall`, no copy-pasted hook JSON.

Local stdio transport only. No SSE, no HTTP server, no host/port binding
-- exposing a user's private notes over a network endpoint is a
deployment decision for the person running this, not something this
package does on its own. See the README for exactly which clients that
covers (all of them take a local stdio server) and which it does not
(ChatGPT's connectors need a remote HTTP endpoint; that's out of scope
here).

Every tool returns structured data (dicts/lists of dicts), never
pre-formatted prose -- the calling model should act on fields, not
re-parse English. Tools never raise past this file: a missing notes_dir,
a bad FTS5 query, or a not-yet-built index all come back as
`{"error": ...}` rather than an MCP-level exception, because a raised
exception is a worse experience for the calling model than a field it can
check.

Requires the `mcp` extra (`pip install atlas-recall[mcp]`) and Python
3.10+, both of which are the SDK's requirements, not this package's --
the rest of atlas-recall stays on the 3.9 floor. See main() below for how
that's enforced without making import errors atlas-recall's problem.
"""
from __future__ import annotations

from typing import Any, Optional

from mcp.server.fastmcp import FastMCP

from . import knowledge
from .cli import _db_path
from .config import load_config
from .retrieval import (MAX_FIELD_BYTES, MAX_PATH_BYTES, MAX_POINTERS, bounded_text,
                        clamp_count, public_pointers, top_pointers)
from .graph_output import bounded_node as _bounded_node, bounded_rows as _bounded_rows

mcp = FastMCP("atlas-recall")



def _cfg_or_error():
    try:
        cfg = load_config()
    except Exception:
        return None, {"error": "invalid recall configuration"}
    if not cfg.notes_dir:
        return None, {"error": "no notes_dir configured -- run `recall init <dir>` first"}
    return cfg, None


def _conn_or_error():
    cfg, err = _cfg_or_error()
    if err:
        return None, err
    try:
        return knowledge.connect(_db_path(cfg, migrate=False), notes_dir=cfg.notes_dir, read_only=True), None
    except knowledge.CorpusMismatch:
        return None, {"error": "graph index needs a safe rebuild: run recall index"}
    except Exception:
        return None, {"error": "graph index unavailable"}


@mcp.tool()
def recall_query(text: str, top_k: Optional[int] = None) -> dict[str, Any]:
    """Retrieve the notes most relevant to `text` -- the same hybrid
    BM25+dense, RRF-fused, recency-decayed ranking the Claude Code hook
    injects automatically. Returns structured pointer records (id, path,
    title, optional bounded body excerpt, score, why) rather than a formatted block; `top_k`
    overrides the configured default count for this call only."""
    cfg, err = _cfg_or_error()
    if err:
        return err
    if top_k is not None:
        cfg.top_k = clamp_count(top_k, MAX_POINTERS)
    try:
        pointers = top_pointers(text, cfg)
    except Exception:
        return {"error": "retrieval unavailable"}
    return {"pointers": public_pointers(pointers)}


@mcp.tool()
def recall_search(query: str, doc_type: Optional[str] = None, n: int = 8) -> dict[str, Any]:
    """Full-text (BM25/FTS5) search over the indexed corpus -- the human
    `recall find` path. `query` uses SQLite FTS5 match syntax. `doc_type`
    optionally restricts to one frontmatter `type`."""
    if not isinstance(query, str) or len(query) > 4096:
        return {"error": "search query exceeds limit"}
    n = clamp_count(n, 50)
    if not n:
        return {"results": []}
    conn, err = _conn_or_error()
    if err:
        return err
    try:
        rows = knowledge.find(conn, query, doc_type=doc_type, n=n)
    except Exception:
        return {"error": "invalid or unavailable graph search"}
    finally:
        conn.close()
    return _bounded_rows("results", rows)


@mcp.tool()
def recall_list_notes(doc_type: Optional[str] = None, limit: int = 100) -> dict[str, Any]:
    """List indexed notes, newest-modified first, optionally filtered by
    frontmatter `type`. Capped at `limit` (default 100)."""
    limit = clamp_count(limit, 100)
    if not limit:
        return {"results": []}
    conn, err = _conn_or_error()
    if err:
        return err
    try:
        rows = knowledge.list_docs(conn, doc_type=doc_type, limit=limit)
    except Exception:
        return {"error": "graph list unavailable"}
    finally:
        conn.close()
    return _bounded_rows("results", rows)


@mcp.tool()
def recall_node(doc_id: str, include_edges: bool = True) -> dict[str, Any]:
    """Get one note by its id (the frontmatter `name`, or filename stem)
    -- bounded body excerpt, plus bounded 1-hop wikilink/frontmatter edges unless
    `include_edges` is False."""
    if len(doc_id.encode("utf-8")) > MAX_PATH_BYTES:
        return {"error": "note identity exceeds response budget"}
    conn, err = _conn_or_error()
    if err:
        return err
    try:
        n = knowledge.node(conn, doc_id)
        if n is None:
            return {"error": "note not found"}
        if not include_edges:
            n = {k: v for k, v in n.items() if k != "edges"}
        return _bounded_node(n)
    except Exception:
        return {"error": "graph note unavailable"}
    finally:
        conn.close()


@mcp.tool()
def recall_trace(doc_id: str, depth: int = 2, kind: Optional[str] = None) -> dict[str, Any]:
    """Follow the wikilink/frontmatter edge graph outward from `doc_id`
    up to `depth` hops (max 3), optionally restricted to one edge `kind`.
    Flags edges whose target no longer exists as divergent."""
    if len(doc_id.encode("utf-8")) > MAX_PATH_BYTES:
        return {"error": "note identity exceeds response budget"}
    conn, err = _conn_or_error()
    if err:
        return err
    try:
        if doc_id not in knowledge.safe_doc_ids(conn):
            return {"error": "note not found"}
        depth = clamp_count(depth, 3)
        rows = knowledge.trace(conn, doc_id, depth=depth, kind=kind) if depth else []
    except Exception:
        return {"error": "graph trace unavailable"}
    finally:
        conn.close()
    return _bounded_rows("edges", rows, {"root": doc_id})


@mcp.tool()
def recall_map(topic: str, n: int = 5) -> dict[str, Any]:
    """The shape of a topic: FTS5 search hits for `topic` plus each hit's
    1-hop wikilink neighbors, so a caller sees what the matching notes
    connect to, not just that they matched."""
    if not isinstance(topic, str) or len(topic) > 4096:
        return {"error": "topic exceeds limit"}
    n = clamp_count(n, 20)
    if not n:
        return {"topic": bounded_text(topic, MAX_FIELD_BYTES), "hits": []}
    conn, err = _conn_or_error()
    if err:
        return err
    try:
        result = knowledge.map_topic(conn, topic, n=n)
    except Exception:
        return {"error": "graph topic unavailable"}
    finally:
        conn.close()
    if not result["hits"]:
        return {"topic": bounded_text(topic, MAX_FIELD_BYTES), "hits": [], "error": "no notes matched"}
    return _bounded_rows("hits", result["hits"], {"topic": bounded_text(topic, MAX_FIELD_BYTES)})


@mcp.tool()
def recall_verify(limit: int = 50) -> dict[str, Any]:
    """Check up to `limit` wikilink/frontmatter edges for divergence
    (target note deleted or renamed) and report which ones are broken."""
    limit = clamp_count(limit, 100)
    if not limit:
        return {"checked": 0, "divergent": 0, "divergent_edges": []}
    cfg, err = _cfg_or_error()
    if err:
        return err
    db_path = _db_path(cfg, migrate=False)
    try:
        lock = knowledge.acquire_writer_lock(db_path)
    except knowledge.WriterLockBusy:
        return {"error": "another indexer is running, try again shortly"}
    except Exception:
        return {"error": "graph verification unavailable"}
    conn = None
    try:
        # Refuse an absent/legacy graph before opening any mutable connection.
        check = knowledge.connect(db_path, notes_dir=cfg.notes_dir, read_only=True)
        check.close()
        conn = knowledge.connect(db_path, notes_dir=cfg.notes_dir)
        result = knowledge.verify(conn, limit=limit)
    except Exception:
        return {"error": "graph verification unavailable; rebuild the index first"}
    finally:
        if conn is not None:
            conn.close()
        knowledge.release_writer_lock(lock)
    return _bounded_rows("divergent_edges", result["divergent_edges"],
                         {"checked": result["checked"], "divergent": result["divergent"]})


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
