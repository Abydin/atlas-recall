"""Regression tests for compatible stat semantics and universal newlines."""
from hashlib import sha256
from types import SimpleNamespace
import stat

import pytest

from atlas_recall import corpus


def _fake_stat(**changes):
    fields = dict(st_dev=17, st_ino=43, st_mtime_ns=31, st_ctime_ns=11,
                  st_birthtime_ns=11, st_size=5, st_nlink=1,
                  st_mode=stat.S_IFREG | 0o600)
    fields.update(changes)
    return SimpleNamespace(**fields)


def test_windows_cross_api_ctime_semantic_discrepancy():
    # CPython 3.13.17+ may expose creation time from lstat and change
    # time from fstat. Both provide the same birthtime, inode and mtime.
    path = _fake_stat()
    handle = _fake_stat(st_ctime_ns=23)
    assert corpus._same_opened_note(path, handle, windows=True)
    assert not corpus._same_opened_note(path, handle, windows=False)
    for change in ({"st_dev": 18}, {"st_ino": 44}, {"st_mtime_ns": 32},
                   {"st_size": 6}, {"st_birthtime_ns": 12}):
        assert not corpus._same_opened_note(path, _fake_stat(st_ctime_ns=23, **change), windows=True)
    with pytest.raises(ValueError, match="regular singly-linked"):
        corpus._same_opened_note(path, _fake_stat(st_nlink=2), windows=True)


def test_older_windows_without_birthtime_still_requires_equal_ctime():
    path = _fake_stat()
    handle = _fake_stat(st_ctime_ns=23)
    del path.st_birthtime_ns
    del handle.st_birthtime_ns
    assert not corpus._same_opened_note(path, handle, windows=True)
    handle.st_ctime_ns = path.st_ctime_ns
    assert corpus._same_opened_note(path, handle, windows=True)


def test_crlf_text_is_normalized_but_digest_is_of_actual_bytes(tmp_path):
    root = tmp_path.resolve()
    path = root / "note.md"
    raw = b"---\r\nname: note\r\n---\r\n\r\nfirst\rsecond\r\n"
    path.write_bytes(raw)
    text, fingerprint, digest = corpus.read_note_text(path, root)
    assert text == "---\nname: note\n---\n\nfirst\nsecond\n"
    assert digest == sha256(raw).hexdigest() and fingerprint[-1] == len(raw)
    exact_text, exact_fingerprint, exact_digest = corpus.read_note_text(path, root, normalize_newlines=False)
    assert exact_text.encode("utf-8") == raw
    assert exact_fingerprint == fingerprint and exact_digest == digest
    assert corpus.read_note(path, root)["body"] == "first\nsecond"


def test_descriptor_ctime_change_during_read_is_still_rejected(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    path = root / "note.md"
    path.write_bytes(b"ordinary note")
    original = corpus.os.fstat
    calls = 0

    def changing_fstat(fd):
        nonlocal calls
        st = original(fd)
        calls += 1
        if calls == 1:
            return st
        fields = {name: getattr(st, name) for name in (
            "st_mode", "st_nlink", "st_size", "st_dev", "st_ino", "st_mtime_ns", "st_ctime_ns"
        )}
        fields["st_ctime_ns"] += 1
        return SimpleNamespace(**fields)

    monkeypatch.setattr(corpus.os, "fstat", changing_fstat)
    with pytest.raises(ValueError, match="note changed while reading"):
        corpus.read_note_text(path, root)
