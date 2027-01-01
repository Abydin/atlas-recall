"""Human-reviewed, atomic note curation.

The exact resolved destination, complete diff and approved revision are fixed
before asking for approval. An UPDATE is never chosen by similarity or an
untrusted path; a changed target is rejected rather than overwritten.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List

from .config import Config
from .corpus import MAX_NOTE_BYTES, load_corpus, read_note_text, safe_root
from .distill import VALID_TYPES, clean_slug
from .files import atomic_write_bytes

PASSTHROUGH_FRONTMATTER_KEYS = ("supersedes", "derived_from")


def _one_line(value, field, *, required=False):
    if not isinstance(value, str) or (required and not value.strip()):
        raise ValueError(f"invalid {field}")
    if any(ord(char) < 32 or 127 <= ord(char) < 160 for char in value):
        raise ValueError(f"control character in {field}")
    return value


def _scalar(value: str) -> str:
    # Plain text for common names/descriptions, quote syntax-sensitive values.
    if not value or value != value.strip() or value[0] in '#:{}[]!&*|>@`"\'%-?' or ":" in value or "#" in value:
        return json.dumps(value, ensure_ascii=False)
    return value


def _validate(op):
    if not isinstance(op, dict) or op.get("op") not in ("ADD", "UPDATE"):
        raise ValueError("unknown operation")
    name = _one_line(op.get("name"), "name", required=True)
    description = _one_line(op.get("description", ""), "description")
    if op.get("type") not in VALID_TYPES:
        raise ValueError("invalid note type")
    body = op.get("body")
    if not isinstance(body, str) or not body.strip():
        raise ValueError("empty or invalid body")
    if any((ord(c) < 32 and c not in "\n\r\t") or 127 <= ord(c) < 160 for c in body):
        raise ValueError("control character in body")
    if len(body.encode("utf-8")) > MAX_NOTE_BYTES:
        raise ValueError("body exceeds size limit")
    extras = {}
    for key in PASSTHROUGH_FRONTMATTER_KEYS:
        if key in op:
            extras[key] = _one_line(op[key], key, required=True)
    return name, description, body, extras


def _dest_for_add(root: Path, name: str):
    if clean_slug(name) != name:
        raise ValueError(f"unsafe note name: {name!r}")
    dest = root / f"{name}.md"
    if os.path.lexists(dest):
        raise ValueError(f"refusing to overwrite existing note: {dest}")
    return dest


def _resolve_update_target(cfg: Config, op: Dict):
    target = op.get("matched_memory")
    if not isinstance(target, dict):
        raise ValueError("UPDATE requires a matched memory")
    docs = load_corpus(cfg.notes_dir)
    key, name = target.get("key"), target.get("name")
    if key:
        matches = [d for d in docs if d["key"] == key and (not name or d["name"] == name)]
    else:
        matches = [d for d in docs if d["name"] == name]
    if len(matches) != 1:
        raise ValueError(f"update target missing or ambiguous: {key or name!r}")
    note = matches[0]
    expected = target.get("content_sha256")
    if expected is not None and expected != note["content_sha256"]:
        raise ValueError("update target changed since proposal")
    # matched_memory.path is advisory only, never a destination.
    return note


def _split_header(raw):
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return []
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    return lines[1:end] if end is not None else []


def _render_note(op, name, description, body, extras, target=None, old=""):
    fields = {"name": target["name"] if target else name,
              "description": description, "type": op["type"], **extras}
    if target is None:
        fields["priority"] = "normal"
    elif "priority" not in target["metadata"]:
        fields["priority"] = target["priority"]
    # Preserve unknown frontmatter and existing priority/provenance on UPDATE.
    # Do not rename the target graph ID implicitly just because a candidate
    # was given a different display name.
    untouched = []
    skipping = False
    for line in _split_header(old):
        if line and not line.startswith((" ", "\t")):
            key = line.partition(":")[0].strip()
            skipping = key in fields and ":" in line
        if not skipping:
            untouched.append(line)
    header = [f"{key}: {_scalar(value)}" for key, value in fields.items()]
    result = "---\n" + "\n".join([*header, *untouched]) + "\n---\n\n" + body.rstrip("\n") + "\n"
    if len(result.encode("utf-8")) > MAX_NOTE_BYTES:
        raise ValueError("note exceeds size limit")
    return result


def _visible(text):
    # Do not let a malicious terminal escape or bidi control spoof the diff.
    # Keep ordinary Unicode visible and escape all nonprintable controls.
    return "".join(c if c.isprintable() or c in "\n\t" else f"\\u{ord(c):04x}" for c in text)


def _describe(op, dest, old, new):
    before_sha = hashlib.sha256(old.encode("utf-8")).hexdigest()
    after_sha = hashlib.sha256(new.encode("utf-8")).hexdigest()
    diff = "".join(difflib.unified_diff(
        old.splitlines(keepends=True), new.splitlines(keepends=True),
        fromfile="current (absent for ADD)", tofile="proposed", n=max(len(old.splitlines()), len(new.splitlines())),
    ))
    lines = [f"{op['op']} {op['name']!r} (type={op['type']})",
             f"  target: {dest}", f"  before SHA-256: {before_sha}",
             f"  proposed SHA-256: {after_sha}", diff or "(no text changes)"]
    return _visible("\n".join(lines))


def apply_ops(ops: List[Dict], cfg: Config, auto_confirm=None) -> Dict:
    """Review one exact operation at a time and atomically publish only approved bytes."""
    applied, skipped, errors = [], [], []
    for op in ops:
        label = op.get("name", "<invalid>") if isinstance(op, dict) else "<invalid>"
        try:
            root = safe_root(cfg.notes_dir)
            name, description, body, extras = _validate(op)
            target = None
            old, expected = "", None
            is_add = op["op"] == "ADD"
            if is_add:
                dest = _dest_for_add(root, name)
            else:
                target = _resolve_update_target(cfg, op)
                dest = Path(target["path"])
                old, expected, digest = read_note_text(dest, root)
                if digest != target["content_sha256"]:
                    raise ValueError("update target changed before review")
            new = _render_note(op, name, description, body, extras, target, old)
            print(_describe(op, dest, old, new))
            if auto_confirm is not None:
                ok = auto_confirm(op)
            else:
                ok = input("Apply this exact reviewed revision? [y/N] ").strip().lower() == "y"
            if not ok:
                print("  -> skipped\n")
                skipped.append(name)
                continue
            # Re-read the exact old bytes after human review; do not re-resolve
            # display names, use an unseen revision, or follow a swapped link.
            if not is_add:
                _, post_review, digest = read_note_text(dest, root)
                if post_review != expected or digest != target["content_sha256"]:
                    raise ValueError("update target changed since review")
            atomic_write_bytes(dest, new.encode("utf-8"), expected=expected, new_only=is_add, root=root)
            applied.append(name)
            print(f"  -> wrote {dest}\n")
        except (OSError, ValueError, TypeError, UnicodeError, EOFError, KeyError) as exc:
            print(_visible(f"{label!r}\n  -> error: {exc}\n"))
            errors.append({"name": label, "error": str(exc)})
    return {"applied": applied, "skipped": skipped, "errors": errors}
