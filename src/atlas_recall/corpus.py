"""Bounded, local Markdown corpus discovery and parsing.

One configured directory is the trust boundary. Never descend into symlink
or hidden directories, read symlinked/hard-linked files, special files,
dataless placeholders or oversized notes. A symlink chosen as notes_dir
itself is intentional and resolves once to the actual root. On POSIX,
descriptor-relative no-follow opens protect even against ancestor replacement
during a read; other platforms also verify containment and file identity
before and after reading.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
from typing import Dict, Iterator, List, Tuple

SF_DATALESS = 0x40000000
MAX_NOTE_BYTES = 1024 * 1024
PRIORITY_LEVELS = ("hard-rule", "high", "normal")
EXCLUDED_BASENAMES = {"MEMORY.md", "INDEX.md"}
EXCLUDED_DIRS = {"_archive", ".snapshots"}
Fingerprint = Tuple[int, int, int, int, int]


def safe_root(notes_dir: str) -> Path:
    if not notes_dir:
        raise ValueError("notes_dir is not configured")
    root = Path(notes_dir).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("notes_dir is not a directory")
    return root


def _dataless(st) -> bool:
    return bool(getattr(st, "st_flags", 0) & SF_DATALESS)


def is_dataless(path: str) -> bool:
    try:
        return _dataless(os.lstat(path))
    except OSError:
        return False


def _valid_parts(path: Path, root: Path) -> tuple:
    parts = path.relative_to(root).parts
    if not parts or path.suffix != ".md" or path.name in EXCLUDED_BASENAMES:
        raise ValueError("not an allowed Markdown note")
    if any(part.startswith(".") or part in EXCLUDED_DIRS for part in parts):
        raise ValueError("ignored note path")
    return parts


def _verify_stat(st) -> Fingerprint:
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        raise ValueError("not a regular singly-linked note")
    if _dataless(st):
        raise ValueError("dataless note")
    if st.st_size > MAX_NOTE_BYTES:
        raise ValueError("note exceeds size limit")
    return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)


def _path_note_stat(path: Path, root: Path):
    """Validate path containment and return the path-side metadata."""
    path, root = Path(path), Path(root)
    parts = _valid_parts(path, root)
    cursor = root
    for part in parts[:-1]:
        cursor /= part
        st = cursor.lstat()
        if not stat.S_ISDIR(st.st_mode) or _dataless(st):
            raise ValueError("unsafe directory")
    result = path.lstat()
    _verify_stat(result)
    if path.resolve(strict=True) != path:
        raise ValueError("symlinked note")
    return result


def requires_content_verification() -> bool:
    """Windows path ctime is creation time, not a reliable revision token.

    A same-size in-place edit can preserve mtime without changing path
    ctime or file identity on NTFS. Derived indexes must verify current
    bytes before reusing records on Windows. POSIX retains the metadata
    fast path; selected note bodies still pass the existing safe reader.
    """
    return os.name == "nt"


def note_fingerprint(path: Path, root: Path) -> Fingerprint:
    """Metadata only, never trigger file hydration. Raise for unsafe paths."""
    return _verify_stat(_path_note_stat(path, root))


def _same_opened_note(by_path, by_fd, *, windows: bool) -> bool:
    """Compare path and descriptor identities using compatible timestamps.

    CPython on Windows can expose creation time in lstat().st_ctime_ns
    but change time in fstat().st_ctime_ns (cpython#157671, including
    3.13.17). Where both views expose birth time, compare that common
    field instead; on older interpreters require exact ctime as before.
    Identity, mtime, size and singly-linked regular-file checks still
    agree across the two APIs. The caller separately requires unchanged
    *full* fingerprints within each API before and after the read.
    """
    path_fp, fd_fp = _verify_stat(by_path), _verify_stat(by_fd)
    path_birth = getattr(by_path, "st_birthtime_ns", None)
    fd_birth = getattr(by_fd, "st_birthtime_ns", None)
    if windows and path_birth is not None and fd_birth is not None:
        return (path_fp[:3], path_birth, path_fp[4]) == (fd_fp[:3], fd_birth, fd_fp[4])
    return path_fp == fd_fp


def iter_note_paths(notes_dir: str) -> Iterator[Path]:
    """Discover eligible notes; sorted, no symlinks or hidden directories."""
    root = safe_root(notes_dir)
    skipped_dataless = 0
    for directory, dirs, files in os.walk(root, followlinks=False):
        d = Path(directory)
        kept = []
        for name in sorted(dirs):
            if name.startswith(".") or name in EXCLUDED_DIRS:
                continue
            try:
                st = (d / name).lstat()
            except OSError:
                continue
            if stat.S_ISDIR(st.st_mode) and not _dataless(st):
                kept.append(name)
        dirs[:] = kept
        for name in sorted(files):
            path = d / name
            if name.startswith(".") or name in EXCLUDED_BASENAMES or path.suffix != ".md":
                continue
            try:
                note_fingerprint(path, root)
            except (OSError, ValueError):
                if is_dataless(path):
                    skipped_dataless += 1
                continue
            if is_dataless(path):  # public helper used by callers/tests
                skipped_dataless += 1
                continue
            yield path
    if skipped_dataless:
        print(f"[recall] {skipped_dataless} note(s) skipped (iCloud-evicted / dataless); "
              "run `recall warm` to materialize them", file=sys.stderr)


def _open_note(path: Path, root: Path) -> int:
    parts = _valid_parts(path, root)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    if os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY"):
        directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for part in parts[:-1]:
                next_dir = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                os.close(directory)
                directory = next_dir
            return os.open(parts[-1], flags | os.O_NOFOLLOW, dir_fd=directory)
        finally:
            os.close(directory)
    return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0))


def read_note_text(path: Path, root: Path, *, normalize_newlines: bool = True) -> Tuple[str, Fingerprint, str]:
    """Return decoded note, stable identity and SHA-256 of actual bytes."""
    path_stat = _path_note_stat(path, root)
    before = _verify_stat(path_stat)
    fd = _open_note(path, root)
    try:
        descriptor_stat = os.fstat(fd)
        descriptor_before = _verify_stat(descriptor_stat)
        if not _same_opened_note(path_stat, descriptor_stat, windows=os.name == "nt"):
            raise ValueError("note changed while opening")
        with os.fdopen(fd, "rb", closefd=False) as fh:
            data = fh.read(MAX_NOTE_BYTES + 1)
        if len(data) > MAX_NOTE_BYTES or _verify_stat(os.fstat(fd)) != descriptor_before:
            raise ValueError("note changed while reading or exceeded limit")
    finally:
        os.close(fd)
    if note_fingerprint(path, root) != before:
        raise ValueError("note changed while reading")
    # Restore the universal-newline behavior of the original text reader.
    # The digest still covers the exact bytes, including CRLF.
    text = data.decode("utf-8")
    if normalize_newlines:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text, before, hashlib.sha256(data).hexdigest()


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        try:
            parsed = json.loads(value)
            if isinstance(parsed, str):
                return parsed
        except ValueError:
            return value[1:-1].replace('\\"', '"')
    if len(value) >= 2 and value[0] == "'" and value[-1] == "'":
        return value[1:-1]
    return value


def read_frontmatter(text: str):
    """Minimal shared parser: flat scalars and one nested metadata level."""
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        return {}, text
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end is None:
        return {}, text
    meta: Dict = {}
    nested = None
    for line in lines[1:end]:
        stripped = line.strip()
        if ":" not in stripped or stripped.startswith("#"):
            continue
        key, _, value = stripped.partition(":")
        key, value = key.strip(), value.strip()
        if not key:
            continue
        if not line.startswith((" ", "\t")):
            nested = key if not value else None
            meta[key] = _unquote(value) if value else {}
        elif nested is not None and isinstance(meta[nested], dict):
            meta[nested][key] = _unquote(value)
    return meta, "\n".join(lines[end + 1:])


def read_note(path: Path, root: Path, *, include_raw_text: bool = False) -> Dict:
    """Read a note; import review can opt into the same verified raw text."""
    path, root = Path(path), Path(root)
    raw, fingerprint, digest = read_note_text(path, root)
    meta, body = read_frontmatter(raw)
    name = meta.get("name")
    if not isinstance(name, str) or not name:
        name = path.stem
    description = meta.get("description", "")
    if not isinstance(description, str):
        description = ""
    priority = meta.get("priority", "normal")
    if priority not in PRIORITY_LEVELS:
        priority = "normal"
    superseded_by = meta.get("superseded-by", "")
    result = {
        "key": path.relative_to(root).with_suffix("").as_posix(),
        "name": name, "description": description, "priority": priority,
        "superseded_by": superseded_by if isinstance(superseded_by, str) else "",
        "path": str(path), "mtime": fingerprint[2] / 1_000_000_000,
        "body": body.strip(), "tokens_text": f"{name} {description} {body}",
        "fingerprint": fingerprint, "content_sha256": digest, "metadata": meta,
    }
    if include_raw_text:
        result["raw_text"] = raw
    return result


def load_corpus(notes_dir: str) -> List[Dict]:
    try:
        root = safe_root(notes_dir)
    except (OSError, ValueError):
        return []
    docs = []
    for path in iter_note_paths(str(root)):
        try:
            docs.append(read_note(path, root))
        except (OSError, ValueError, UnicodeError):
            continue
    return docs


WIKILINK_RE = re.compile(r"\[\[([^\]]+)\]\]")


FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
WIKILINK_PLACEHOLDER_DENYLIST = {"name", "link", "links", "their-name", "the-name", "slug"}


def wikilinks(body: str):
    stripped = INLINE_CODE_RE.sub(" ", FENCED_CODE_RE.sub(" ", body))
    return {slug for slug in WIKILINK_RE.findall(stripped)
            if slug.lower() not in WIKILINK_PLACEHOLDER_DENYLIST}
