"""Incremental, local lexical index for the live CLI/hook/MCP paths.

Markdown remains authoritative. Persist only derived term postings and
small metadata; hydrate selected notes from the safe corpus reader on each
query. Every refresh checks the filesystem fingerprint; missing, excluded
or unsafe files are removed before querying. The graph index is independent.
"""
from __future__ import annotations

import json
import os
import sqlite3
import stat
from collections import Counter, defaultdict
from pathlib import Path

from .bm25 import query_terms, ranked_postings, tokenize
from .config import default_corpus_dir, resolve_config_path

# Change this directory name if tokenization/index schema semantics change.
CACHE_VERSION = "lexical-v2"


def _private_db(root, cache_parent=None):
    # Built-in synthetic evaluations own a TemporaryDirectory. Keep
    # their derived index inside it, rather than leaving a new permanent
    # user cache for every temporary fixture path.
    parent = (Path(default_corpus_dir(resolve_config_path(), str(root)))
              if cache_parent is None else Path(cache_parent).resolve(strict=True))
    directory = parent / CACHE_VERSION
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = directory.lstat()
    if not stat.S_ISDIR(st.st_mode):
        raise OSError("lexical cache directory is not a regular directory")
    if os.name == "posix":
        if st.st_uid != os.getuid() or stat.S_IMODE(st.st_mode) & 0o077:
            raise OSError("lexical cache directory is not private")
    path = directory / "index.sqlite3"
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags, 0o600)
    except FileExistsError:
        st = path.lstat()
        if (not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or
                (os.name == "posix" and
                 (st.st_uid != os.getuid() or stat.S_IMODE(st.st_mode) & 0o077))):
            raise OSError("lexical cache database is not private")
    else:
        os.close(fd)
    return path


_SCHEMA = """
CREATE TABLE IF NOT EXISTS notes (
    key TEXT PRIMARY KEY, fingerprint TEXT NOT NULL,
    metadata TEXT NOT NULL, length INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS postings (
    term TEXT NOT NULL, key TEXT NOT NULL REFERENCES notes(key) ON DELETE CASCADE,
    count INTEGER NOT NULL, PRIMARY KEY(term, key)
);
CREATE INDEX IF NOT EXISTS postings_note ON postings(key);
"""


class LexicalCache:
    """Context-managed incremental index; holds a coherent SQLite snapshot."""

    def __init__(self, cfg, *, cache_parent=None):
        from .corpus import safe_root
        self.root = safe_root(cfg.notes_dir)
        self.conn = sqlite3.connect(_private_db(self.root, cache_parent), timeout=0.2)
        try:
            self.conn.execute("PRAGMA foreign_keys=ON")
            self.conn.execute("PRAGMA secure_delete=ON")
            self.conn.executescript(_SCHEMA)
        except Exception:
            self.conn.close()
            raise

    def close(self):
        self.conn.close()

    def __enter__(self):
        try:
            self.refresh()
            return self
        except Exception:
            self.close()
            raise

    def __exit__(self, *args):
        self.close()

    def refresh(self):
        from .corpus import iter_note_paths, note_fingerprint, read_note, requires_content_verification
        conn = self.conn
        # Serializes cache writers. The short SQLite busy timeout permits
        # falling back to direct safe retrieval rather than blocking a hook.
        conn.execute("BEGIN IMMEDIATE")
        try:
            previous = dict(conn.execute("SELECT key, fingerprint FROM notes"))
            verify_content = requires_content_verification()
            previous_hashes = ({key: json.loads(meta).get("content_sha256")
                                for key, meta in conn.execute("SELECT key, metadata FROM notes")}
                               if verify_content else {})
            seen = set()
            for path in iter_note_paths(self.root):
                key = Path(path).relative_to(self.root).with_suffix("").as_posix()
                try:
                    before = note_fingerprint(path, self.root)
                except (OSError, ValueError):
                    continue
                fingerprint = json.dumps(before, separators=(",", ":"))
                if previous.get(key) == fingerprint and not verify_content:
                    seen.add(key)
                    continue
                # Superseded, unreadable or raced notes are never trusted.
                try:
                    doc = read_note(path, self.root)
                    after = note_fingerprint(path, self.root)
                    if before != after or doc["fingerprint"] != before or doc["key"] != key:
                        continue
                except (OSError, ValueError, UnicodeError):
                    continue
                digest = doc.get("content_sha256")
                if not digest:
                    continue
                if (verify_content and previous.get(key) == fingerprint
                        and previous_hashes.get(key) == digest):
                    # Retain postings only after checking current bytes; no
                    # retokenization for unchanged Windows notes.
                    seen.add(key)
                    continue
                counts = Counter(tokenize(doc["tokens_text"]))
                metadata = {k: doc[k] for k in ("key", "name", "description",
                           "priority", "superseded_by", "path", "mtime")}
                metadata["content_sha256"] = digest
                if doc.get("superseded_by"):
                    counts.clear()
                conn.execute("DELETE FROM notes WHERE key=?", (key,))
                conn.execute("INSERT INTO notes VALUES (?, ?, ?, ?)",
                             (key, fingerprint, json.dumps(metadata, ensure_ascii=False),
                              sum(counts.values())))
                conn.executemany("INSERT INTO postings VALUES (?, ?, ?)",
                                 ((term, key, n) for term, n in counts.items()))
                seen.add(key)
            conn.executemany("DELETE FROM notes WHERE key=?",
                             ((key,) for key in previous.keys() - seen))
            # Commit cache changes durably then open a read transaction;
            # the refresh and subsequent read are separate snapshots, but
            # hydrate independently rechecks the current source fingerprint.
            conn.commit()
            conn.execute("BEGIN")
        except Exception:
            conn.rollback()
            raise

    def metadata(self):
        return [json.loads(row[0]) for row in self.conn.execute(
            "SELECT metadata FROM notes ORDER BY key")]

    def rank(self, query: str, topn: int, strict: bool):
        terms = query_terms(query)
        if not terms:
            return []
        placeholders = ",".join("?" for _ in terms)
        postings = defaultdict(dict)
        lengths = {}
        for term, key, count, length in self.conn.execute(
            "SELECT p.term,p.key,p.count,n.length FROM postings p JOIN notes n "
            f"ON p.key=n.key WHERE p.term IN ({placeholders})", terms
        ):
            postings[term][key] = count
            lengths[key] = length
        n, total = self.conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(length),0) FROM notes WHERE length > 0").fetchone()
        return ranked_postings(terms, postings, lengths, n, total, topn, strict)

    def hydrate(self, metadata):
        """Read the currently safe source; never return stale cached content."""
        from .corpus import note_fingerprint, read_note
        row = self.conn.execute("SELECT fingerprint FROM notes WHERE key=?",
                                (metadata["key"],)).fetchone()
        path = Path(metadata["path"])
        if row is None:
            return None
        try:
            if json.dumps(note_fingerprint(path, self.root), separators=(",", ":")) != row[0]:
                return None
            doc = read_note(path, self.root)
            if json.dumps(note_fingerprint(path, self.root), separators=(",", ":")) != row[0]:
                return None
            if metadata.get("content_sha256") != doc.get("content_sha256"):
                return None
            return doc if doc["key"] == metadata["key"] and not doc.get("superseded_by") else None
        except (OSError, ValueError, UnicodeError):
            return None
