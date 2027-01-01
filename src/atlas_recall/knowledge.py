"""
Knowledge graph over the same notes corpus retrieval.py reads: a SQLite
FTS5 full-text index plus a wikilink/frontmatter edge graph, so a human can
search and trace links by hand (`recall find`, `recall node`, `recall
trace`, `recall map`, `recall verify`) the exact corpus the automatic
`recall query` path retrieves from. One directory, one config, one index --
retrieval and search are two interfaces on the same engine, not two
products bolted together.

This package has no concept of "project" -- it indexes ONE directory you
point it at, nothing more. What it does: frontmatter parsing, wikilink
edge derivation, FTS5 search, recursive trace, and divergence tracking for
stale links.

Index generations commit atomically; target divergence is recomputed on
every successful pass, including unchanged source notes.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import corpus, graph_storage

from .corpus import (
    WIKILINK_RE, wikilinks, read_frontmatter, safe_root,
    iter_note_paths, note_fingerprint, read_note_text,
)

HEADING_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)

DDL = """
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS meta (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS docs (
  id          TEXT PRIMARY KEY,
  type        TEXT NOT NULL,
  title       TEXT NOT NULL,
  description TEXT NOT NULL DEFAULT '',
  path        TEXT NOT NULL,
  mtime       INTEGER NOT NULL,
  hash        TEXT NOT NULL,
  body        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_docs_type ON docs(type);
CREATE TABLE IF NOT EXISTS docs_fingerprint (id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS edges (
  src           TEXT NOT NULL,
  dst           TEXT NOT NULL,
  kind          TEXT NOT NULL,
  last_verified INTEGER NOT NULL,
  divergence    INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (src, dst, kind)
);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst);
CREATE INDEX IF NOT EXISTS idx_edges_verify ON edges(divergence DESC, last_verified ASC);

CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
  title, description, body,
  content = 'docs', content_rowid = 'rowid',
  tokenize = 'porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS docs_ai AFTER INSERT ON docs BEGIN
  INSERT INTO docs_fts(rowid, title, description, body)
  VALUES (new.rowid, new.title, new.description, new.body);
END;
CREATE TRIGGER IF NOT EXISTS docs_ad AFTER DELETE ON docs BEGIN
  INSERT INTO docs_fts(docs_fts, rowid, title, description, body)
  VALUES('delete', old.rowid, old.title, old.description, old.body);
END;
CREATE TRIGGER IF NOT EXISTS docs_au AFTER UPDATE ON docs BEGIN
  INSERT INTO docs_fts(docs_fts, rowid, title, description, body)
  VALUES('delete', old.rowid, old.title, old.description, old.body);
  INSERT INTO docs_fts(rowid, title, description, body)
  VALUES (new.rowid, new.title, new.description, new.body);
END;
"""


def extract_wikilinks(body: str):
    return wikilinks(body)


def parse_frontmatter(text: str):
    return read_frontmatter(text)


def infer_type(meta: Dict, filename_stem: str) -> str:
    if isinstance(meta.get("type"), str) and meta["type"]:
        return meta["type"]
    m = meta.get("metadata")
    if isinstance(m, dict) and m.get("type"):
        return m["type"]
    for prefix, t in (("feedback-", "feedback"), ("reference-", "reference"),
                      ("project-", "project"), ("idea-", "idea")):
        if filename_stem.startswith(prefix):
            return t
    return "doc"


def infer_title(meta: Dict, body: str, filename_stem: str) -> str:
    if isinstance(meta.get("name"), str) and meta["name"]:
        return meta["name"]
    m = HEADING_RE.search(body)
    if m:
        return m.group(1).strip()
    return filename_stem


def sha256_of(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _enumerate_files(notes_dir: Path) -> List[Path]:
    return sorted(iter_note_paths(str(notes_dir)))


def parse_doc(path: Path, root: Path = None) -> Dict:
    root = root if root is not None else safe_root(str(path.parent))
    path = Path(path).absolute()
    raw, fingerprint, content_hash = read_note_text(path, root)
    meta, body = parse_frontmatter(raw)
    stem = path.stem
    doc_id = meta.get("name") if isinstance(meta.get("name"), str) and meta.get("name") else stem
    doc_type = infer_type(meta, stem) if meta else "doc"
    title = infer_title(meta, body, stem)
    description = meta.get("description", "") if isinstance(meta.get("description"), str) else ""
    return {
        "id": doc_id, "type": doc_type, "title": title, "description": description,
        "path": str(path), "mtime_ns": fingerprint[2], "hash": content_hash, "body": body,
        "meta": meta, "fingerprint": json.dumps(fingerprint),
    }


# --------------------------------------------------------------------------
# Writer lock -- guards index/rebuild/verify (the paths that write the DB).
# Reads (find/node/trace/map) never take it.
# --------------------------------------------------------------------------
class WriterLockBusy(Exception):
    pass


class CorpusMismatch(Exception):
    """Raised when an index db's recorded notes_dir doesn't match the
    notes_dir of the config asking to use it. Two different corpora must
    never silently share an index -- see cli._db_path()."""


def _lock_path(db_path: Path) -> Path:
    return Path(str(db_path) + ".lock")


def _try_lock(fh) -> None:
    if os.name == "nt":
        import msvcrt
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def acquire_writer_lock(db_path: Path, timeout: float = 60.0, poll: float = 0.5,
                        *, private_parent: bool = True):
    db_path, _ = graph_storage.validate(db_path, create_parent=True, private_parent=private_parent)
    lock_path = _lock_path(db_path)
    fh = os.fdopen(graph_storage.open_private(lock_path), "r+b")
    if os.name == "nt" and os.fstat(fh.fileno()).st_size == 0:
        fh.write(b"\0")
        fh.flush()
    deadline = time.monotonic() + timeout
    while True:
        try:
            _try_lock(fh)
            return fh
        except OSError:
            if time.monotonic() >= deadline:
                fh.close()
                raise WriterLockBusy()
            time.sleep(poll)


def release_writer_lock(fh) -> None:
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    finally:
        fh.close()


# --------------------------------------------------------------------------
# DB
# --------------------------------------------------------------------------
def _normalize_notes_dir(notes_dir: str) -> str:
    return os.path.normpath(os.path.abspath(os.path.expanduser(notes_dir)))


def _check_or_stamp_corpus(conn: sqlite3.Connection, notes_dir: str) -> None:
    """Guard against silently serving an index built from a different
    notes_dir than the one asking to use it. A brand-new, empty db gets
    stamped with this notes_dir; an existing one gets checked against it.
    A db with docs in it but no stamp predates corpus tracking -- it can't
    be verified, so it's refused rather than trusted."""
    target = _normalize_notes_dir(notes_dir)
    row = conn.execute("SELECT value FROM meta WHERE key = 'notes_dir'").fetchone()
    if row is None:
        has_docs = conn.execute("SELECT 1 FROM docs LIMIT 1").fetchone() is not None
        if has_docs:
            raise CorpusMismatch(
                "index at this path has documents but no recorded notes_dir "
                f"-- can't verify it was built from {notes_dir!r}. Run "
                "`recall index --rebuild` to rebuild it cleanly for this "
                "notes_dir."
            )
        conn.execute("INSERT INTO meta(key, value) VALUES('notes_dir', ?)", (target,))
        conn.commit()
        return
    if row[0] != target:
        raise CorpusMismatch(
            f"index at this path was built from notes_dir={row[0]!r}, but "
            f"the active config points at {target!r}. Refusing to serve a "
            "mismatched corpus -- run `recall index --rebuild` against the "
            "correct notes_dir."
        )


def connect(db_path: Path, fresh: bool = False, notes_dir: str = None,
            read_only: bool = False) -> sqlite3.Connection:
    try:
        db_path, existing = graph_storage.validate(
            db_path, create_parent=not read_only, require_db=read_only)
    except (graph_storage.UnsafeGraphStorage, OSError) as exc:
        raise CorpusMismatch(str(exc) if isinstance(exc, graph_storage.UnsafeGraphStorage)
                             else "safe graph index unavailable -- run `recall index` first") from exc
    if fresh and (read_only or existing is not None):
        # The CLI uses transactional reset=True, not destructive path deletion.
        raise CorpusMismatch("refusing destructive fresh open; use `recall index --rebuild`")
    if not read_only and existing is None:
        fd = graph_storage.open_private(db_path)
        os.close(fd)
    # Open only an already-created and validated path. SQLite cannot create
    # an accidentally broader file via its default permissions.
    db_path, before = graph_storage.validate(db_path, require_db=True)
    conn = sqlite3.connect(db_path.as_uri() + ("?mode=ro" if read_only else "?mode=rw"), uri=True)
    try:
        _, current = graph_storage.validate(db_path, require_db=True)
        if (before.st_dev, before.st_ino) != (current.st_dev, current.st_ino):
            raise CorpusMismatch("graph database identity changed while opening")
        if read_only:
            _require_generation(conn, notes_dir)
        else:
            conn.executescript(DDL)
            conn.commit()
            if notes_dir is not None:
                _check_or_stamp_corpus(conn, notes_dir)
        # SQLite derives rollback/WAL/SHM permissions from the main file.
        # Recheck artifacts before returning any connection to callers.
        graph_storage.validate(db_path, require_db=True)
    except BaseException:
        conn.close()
        raise
    return conn


def is_corrupt_sqlite(exc: sqlite3.DatabaseError) -> bool:
    """Recognize corruption only, not I/O, lock or quota failures."""
    code = getattr(exc, "sqlite_errorcode", None)
    if code is not None:
        return (int(code) & 0xff) in (11, 26)  # SQLITE_CORRUPT, SQLITE_NOTADB
    return str(exc).lower() in ("database disk image is malformed", "file is not a database")


def graph_is_corrupt(db_path: Path) -> bool:
    """Side-effect-free integrity probe for a closed graph without sidecars.

    Ordinary read-only SQLite can create WAL/SHM files itself for a WAL-mode
    header. Immutable is safe only for a validated graph without sidecars,
    under the caller's writer lock. Existing WAL contents must be included
    by a normal read-only connection, never hidden by immutable mode.
    """
    db_path, before = graph_storage.validate(db_path)
    if before is None or before.st_size == 0:
        return False
    immutable = not graph_storage.has_sidecars(db_path)
    if immutable:
        graph_storage.no_sidecars(db_path)
    conn = None
    try:
        uri = db_path.as_uri() + "?mode=ro" + ("&immutable=1" if immutable else "")
        conn = sqlite3.connect(uri, uri=True)
        corrupt = conn.execute("PRAGMA quick_check").fetchall() != [("ok",)]
    except sqlite3.DatabaseError as exc:
        if not is_corrupt_sqlite(exc):
            raise
        corrupt = True
    finally:
        if conn is not None:
            conn.close()
    if immutable:
        # If a client appeared during the probe, refuse recovery rather than
        # acting on a snapshot that might not include its WAL contents.
        graph_storage.no_sidecars(db_path)
        _, after = graph_storage.validate(db_path, require_db=True)
        if graph_storage._revision(before) != graph_storage._revision(after):
            raise CorpusMismatch("graph changed during corruption probe")
    return corrupt


def recover_corrupt_graph(db_path: Path, notes_dir: Path):
    """Rebuild an explicitly requested private corrupt graph under writer lock.

    Stage and check a separate complete database, preserve exact previous bytes
    privately, then atomically swap. Never replace a database with live
    sidecars or an unsafe path.
    """
    import tempfile

    db_path, old = graph_storage.validate(db_path, require_db=True)
    graph_storage.no_sidecars(db_path)
    fd, staged_name = tempfile.mkstemp(prefix=".recall-rebuild-", suffix=".db", dir=db_path.parent)
    staged = Path(staged_name)
    staged_id = os.fstat(fd)
    os.close(fd)
    try:
        conn = connect(staged, notes_dir=str(notes_dir))
        try:
            stats = run_index_pass(conn, notes_dir, full=True)
            if conn.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise CorpusMismatch("fresh staged graph failed integrity verification")
            _require_generation(conn, str(notes_dir))
            if conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] != 0:
                raise CorpusMismatch("fresh staged graph checkpoint was busy")
            if conn.execute("PRAGMA journal_mode=DELETE").fetchone() != ("delete",):
                raise CorpusMismatch("fresh staged graph could not close WAL mode")
        finally:
            conn.close()
        graph_storage.no_sidecars(staged)
        backup = graph_storage.backup_and_replace_corrupt_graph(db_path, staged, old)
        return stats, backup
    finally:
        graph_storage.clean_stage(staged, staged_id)


def all_doc_ids(conn) -> set:
    return {r[0] for r in conn.execute("SELECT id FROM docs")}


def upsert_doc(conn, d: Dict) -> None:
    existing = conn.execute("SELECT id FROM docs WHERE id = ?", (d["id"],)).fetchone()
    if existing:
        conn.execute(
            "UPDATE docs SET type=?, title=?, description=?, path=?, mtime=?, hash=?, body=? WHERE id=?",
            (d["type"], d["title"], d["description"], d["path"], d["mtime_ns"], d["hash"], d["body"], d["id"]),
        )
    else:
        conn.execute(
            "INSERT INTO docs(id, type, title, description, path, mtime, hash, body) VALUES(?,?,?,?,?,?,?,?)",
            (d["id"], d["type"], d["title"], d["description"], d["path"], d["mtime_ns"], d["hash"], d["body"]),
        )


def derive_edges_for_doc(d: Dict, ids: set) -> List[Tuple[str, str, str]]:
    edges = []
    for slug in extract_wikilinks(d["body"]):
        edges.append((d["id"], slug, "link"))
    meta = d.get("meta") or {}
    if isinstance(meta.get("derived_from"), str) and meta["derived_from"]:
        edges.append((d["id"], meta["derived_from"], "derived-from"))
    if isinstance(meta.get("supersedes"), str) and meta["supersedes"]:
        edges.append((d["id"], meta["supersedes"], "supersedes"))
    return edges


def verify_target(dst: str, known_ids: set) -> bool:
    return dst in known_ids


def upsert_edge(conn, src, dst, kind, known_ids, now) -> int:
    ok = verify_target(dst, known_ids)
    row = conn.execute(
        "SELECT last_verified FROM edges WHERE src=? AND dst=? AND kind=?", (src, dst, kind)
    ).fetchone()
    last_verified = now if ok else (row[0] if row else 0)
    divergence = 0 if ok else 1
    if row:
        conn.execute(
            "UPDATE edges SET last_verified=?, divergence=? WHERE src=? AND dst=? AND kind=?",
            (last_verified, divergence, src, dst, kind),
        )
    else:
        conn.execute(
            "INSERT INTO edges(src, dst, kind, last_verified, divergence) VALUES(?,?,?,?,?)",
            (src, dst, kind, last_verified, divergence),
        )
    return divergence


def run_index_pass(conn, notes_dir: Path, full: bool = True, reset: bool = False) -> Dict:
    """Publish the document and edge generation in one SQLite transaction.

    Build staging rows from bounded source reads before writing; a failed scan,
    duplicate id or edge write keeps the previous generation intact.
    """
    root = safe_root(str(notes_dir))
    stamp = conn.execute("SELECT value FROM meta WHERE key='notes_dir'").fetchone()
    if not reset and stamp and stamp[0] != _normalize_notes_dir(str(notes_dir)):
        raise CorpusMismatch("index belongs to a different corpus -- rebuild explicitly")
    discovered = _enumerate_files(root)
    existing = {} if reset else {
        r[0]: r for r in conn.execute(
            "SELECT d.path, d.id, d.mtime, d.hash, f.fingerprint FROM docs d "
            "LEFT JOIN docs_fingerprint f ON f.id=d.id")
    }
    discovered_paths = {str(f) for f in discovered}
    removed_paths = set(existing) - discovered_paths
    changed_docs, unchanged_rows = [], []
    skipped_invalid_utf8 = 0
    verify_content = corpus.requires_content_verification()
    ids = {}
    for path in discovered:
        path_str = str(path)
        prior = existing.get(path_str)
        # Any read error aborts this generation rather than silently mixing
        # prior rows with new rows. Intentionally filtered paths are removed.
        fingerprint = json.dumps(note_fingerprint(path, root))
        if not full and not verify_content and prior is not None and prior[4] == fingerprint:
            doc_id = prior[1]
            unchanged_rows.append((doc_id, prior[2], fingerprint))
        else:
            try:
                d = parse_doc(path, root)
            except UnicodeDecodeError:
                # Invalid Markdown is not a readable note. Remove any stale
                # row for it, without letting one malformed file disable the
                # whole graph. Other I/O errors still abort this generation.
                skipped_invalid_utf8 += 1
                if prior is not None:
                    removed_paths.add(path_str)
                continue
            doc_id = d["id"]
            if not full and prior is not None and prior[1] == doc_id and prior[3] == d["hash"]:
                unchanged_rows.append((doc_id, d["mtime_ns"], d["fingerprint"]))
            else:
                changed_docs.append(d)
        if doc_id in ids:
            raise ValueError(f"duplicate note id {doc_id!r}: {ids[doc_id]!r} and {path_str!r}")
        ids[doc_id] = path_str

    removed = len(removed_paths)
    verified = divergent = 0
    now = int(time.time())
    with conn:
        if reset:
            conn.execute("DELETE FROM edges")
            conn.execute("DELETE FROM docs_fingerprint")
            conn.execute("DELETE FROM docs")
            conn.execute("DELETE FROM meta WHERE key='notes_dir'")
            conn.execute("INSERT INTO meta(key,value) VALUES('notes_dir',?)",
                         (_normalize_notes_dir(str(notes_dir)),))
        else:
            obsolete = {existing[p][1] for p in removed_paths}
            obsolete.update(existing[d["path"]][1] for d in changed_docs
                            if d["path"] in existing and existing[d["path"]][1] != d["id"])
            for doc_id in obsolete:
                conn.execute("DELETE FROM edges WHERE src=?", (doc_id,))
                conn.execute("DELETE FROM docs_fingerprint WHERE id=?", (doc_id,))
                conn.execute("DELETE FROM docs WHERE id=?", (doc_id,))
        for doc_id, mtime, fp in unchanged_rows:
            conn.execute("UPDATE docs SET mtime=? WHERE id=?", (mtime, doc_id))
            conn.execute("INSERT OR REPLACE INTO docs_fingerprint VALUES(?,?)", (doc_id, fp))
        for d in changed_docs:
            upsert_doc(conn, d)
            conn.execute("INSERT OR REPLACE INTO docs_fingerprint VALUES(?,?)",
                         (d["id"], d["fingerprint"]))
            conn.execute("DELETE FROM edges WHERE src=?", (d["id"],))
            for src, dst, kind in derive_edges_for_doc(d, set(ids)):
                upsert_edge(conn, src, dst, kind, set(ids), now)
                verified += 1
        # Recompute target existence for all surviving edges, even when only
        # the target changed. No stale dangling-link flags across generations.
        conn.execute("UPDATE edges SET divergence=CASE WHEN dst IN (SELECT id FROM docs) THEN 0 ELSE 1 END, "
                     "last_verified=CASE WHEN dst IN (SELECT id FROM docs) THEN ? ELSE last_verified END", (now,))
        divergent = conn.execute("SELECT count(*) FROM edges WHERE divergence=1").fetchone()[0]
        conn.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('notes_dir',?)",
                     (_normalize_notes_dir(str(notes_dir)),))
        conn.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('safe_graph_schema','1')")
    return {"discovered": len(discovered), "removed": removed, "changed": len(changed_docs),
            "unchanged": len(unchanged_rows), "edges_verified": verified, "edges_divergent": divergent,
            "skipped_invalid_utf8": skipped_invalid_utf8}


# --------------------------------------------------------------------------
# Query-side commands (no writer lock -- read the live DB only)
# --------------------------------------------------------------------------
def _require_generation(conn, notes_dir=None):
    """Refuse legacy graphs without proof of bounded, contained ingestion."""
    try:
        marker = conn.execute("SELECT value FROM meta WHERE key='safe_graph_schema'").fetchone()
        stored = conn.execute("SELECT value FROM meta WHERE key='notes_dir'").fetchone()
    except sqlite3.Error as exc:
        raise CorpusMismatch("legacy graph index -- run `recall index` first") from exc
    if marker != ("1",) or not stored:
        raise CorpusMismatch("legacy or missing safe graph index -- run `recall index` first")
    if notes_dir is not None and stored[0] != _normalize_notes_dir(notes_dir):
        raise CorpusMismatch("index belongs to a different corpus")
    return stored[0]


def safe_doc_ids(conn) -> set:
    """Return only current, eligible source identities, never stale cached text."""
    source = _require_generation(conn)
    try:
        root = safe_root(source)
    except (OSError, ValueError):
        return set()
    ids = set()
    verify_content = corpus.requires_content_verification()
    for doc_id, path, fingerprint, content_hash in conn.execute(
        "SELECT d.id, d.path, f.fingerprint, d.hash FROM docs d JOIN docs_fingerprint f ON d.id=f.id"
    ):
        try:
            path = Path(path)
            if json.dumps(note_fingerprint(path, root)) != fingerprint:
                continue
            if verify_content:
                _text, actual_fp, digest = read_note_text(path, root)
                if json.dumps(actual_fp) != fingerprint or digest != content_hash:
                    continue
            ids.add(doc_id)
        except (OSError, ValueError, UnicodeError):
            continue
    return ids


def find(conn, query: str, doc_type: Optional[str] = None, n: int = 8) -> List[Dict]:
    safe = safe_doc_ids(conn)
    sql = ("SELECT d.id FROM docs_fts JOIN docs d ON d.rowid=docs_fts.rowid WHERE docs_fts MATCH ?")
    params: List = [query]
    if doc_type:
        sql += " AND d.type = ?"
        params.append(doc_type)
    sql += " ORDER BY bm25(docs_fts, 8.0, 4.0, 1.0), d.mtime DESC, d.id"
    cap = max(1, min(n, 100))
    out = []
    for (doc_id,) in conn.execute(sql, params):
        if doc_id not in safe:
            continue
        r = conn.execute("SELECT id,type,title,description,path FROM docs WHERE id=?", (doc_id,)).fetchone()
        out.append({"id": r[0], "type": r[1], "title": r[2], "description": r[3], "path": r[4]})
        if len(out) >= cap:
            break
    return out


def list_docs(conn, doc_type: Optional[str] = None, limit: int = 100) -> List[Dict]:
    safe = safe_doc_ids(conn)
    sql = "SELECT id FROM docs"
    params: List = []
    if doc_type:
        sql += " WHERE type = ?"
        params.append(doc_type)
    sql += " ORDER BY mtime DESC,id"
    cap = max(1, min(limit, 1000))
    out = []
    for (doc_id,) in conn.execute(sql, params):
        if doc_id not in safe:
            continue
        r = conn.execute("SELECT id,type,title,description,path,mtime FROM docs WHERE id=?", (doc_id,)).fetchone()
        out.append({"id": r[0], "type": r[1], "title": r[2], "description": r[3],
                    "path": r[4], "mtime_ns": r[5]})
        if len(out) >= cap:
            break
    return out


def _neighbors(conn, doc_id, safe, kind=None):
    out = []
    sql = "SELECT dst,kind FROM edges WHERE src=?"
    params = [doc_id]
    if kind:
        sql += " AND kind=?"
        params.append(kind)
    sql += " ORDER BY dst,kind LIMIT 100"
    for dst, edge_kind in conn.execute(sql, params):
        title = conn.execute("SELECT title FROM docs WHERE id=?", (dst,)).fetchone() if dst in safe else None
        out.append({"dst": dst, "kind": edge_kind, "target_title": title[0] if title else dst,
                    "divergent": dst not in safe})
    return out


def node(conn, doc_id: str) -> Optional[Dict]:
    safe = safe_doc_ids(conn)
    if doc_id not in safe:
        return None
    row = conn.execute(
        "SELECT id,type,title,description,path,mtime,body FROM docs WHERE id=?", (doc_id,)
    ).fetchone()
    return {"id": row[0], "type": row[1], "title": row[2], "description": row[3],
            "path": row[4], "mtime_ns": row[5], "body": row[6], "edges": _neighbors(conn, doc_id, safe)}


def trace(conn, doc_id: str, depth: int = 2, kind: Optional[str] = None) -> List[Dict]:
    from collections import deque
    depth = max(1, min(depth, 3))
    safe = safe_doc_ids(conn)
    queue = deque([(doc_id, 1)])
    visited = {doc_id}
    out = []
    while queue and len(out) < 100:
        src, level = queue.popleft()
        if src not in safe:
            continue
        for neighbor in _neighbors(conn, src, safe, kind=kind):
            out.append({"src": src, **neighbor, "depth": level})
            dst = neighbor["dst"]
            if level < depth and dst in safe and dst not in visited:
                queue.append((dst, level + 1))
                visited.add(dst)
            if len(out) >= 100:
                break
    return out


def verify(conn, limit: int = 50) -> Dict:
    known_ids = safe_doc_ids(conn)
    now = int(time.time())
    cap = max(1, min(limit, 1000))
    # Materialize a bounded batch before modifying its sort-index columns.
    # Updating last_verified/divergence during a scan of idx_edges_verify
    # can move a row ahead of the active cursor and visit it twice.
    rows = conn.execute(
        "SELECT src,dst,kind FROM edges ORDER BY divergence DESC,last_verified ASC,src,dst,kind"
    )
    batch = []
    try:
        for src, dst, kind in rows:
            if src in known_ids:
                batch.append((src, dst, kind))
                if len(batch) >= cap:
                    break
    finally:
        rows.close()
    divergent_edges = []
    with conn:
        for src, dst, kind in batch:
            if upsert_edge(conn, src, dst, kind, known_ids, now):
                divergent_edges.append({"src": src, "dst": dst, "kind": kind})
    return {"checked": len(batch), "divergent": len(divergent_edges),
            "divergent_edges": divergent_edges}


def map_topic(conn, topic: str, n: int = 5) -> Dict:
    hits = find(conn, topic, n=n)
    safe = safe_doc_ids(conn)
    return {"topic": topic, "hits": [dict(hit, neighbors=_neighbors(conn, hit["id"], safe))
                                     for hit in hits if hit["id"] in safe]}
