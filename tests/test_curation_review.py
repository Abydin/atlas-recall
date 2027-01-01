"""Synthetic curation regressions: exact destinations and exact review text."""
import hashlib
from pathlib import Path

from atlas_recall.apply import _describe, _visible, apply_ops
from atlas_recall.config import Config
from atlas_recall.distill import distill


def _write(path, name):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f"---\nname: {name}\n---\noriginal".encode("utf-8"))


def _candidate(updates):
    return {"name": "revision", "description": "d", "body": "replacement",
            "updates": updates}


def _legacy(target):
    return {"op": "UPDATE", "name": "revision", "description": "d",
            "body": "replacement", "type": "reference", "matched_memory": target}


def test_bare_key_and_display_name_collision_is_rejected(tmp_path, capsys):
    root = tmp_path / "notes"
    daily = root / "daily.md"
    log = root / "work" / "log.md"
    _write(daily, "Journal")
    _write(log, "daily")
    cfg = Config(notes_dir=str(root))
    original = (daily.read_bytes(), log.read_bytes())
    assert distill([_candidate("daily")], cfg) == []
    assert "ambiguous" in capsys.readouterr().err

    confirms = []
    result = apply_ops([_legacy({"name": "daily"})], cfg,
                       auto_confirm=lambda op: confirms.append(op) or True)
    assert not result["applied"] and "ambiguous" in result["errors"][0]["error"]
    assert not confirms
    assert (daily.read_bytes(), log.read_bytes()) == original


def test_exact_path_key_and_explicit_structured_root_key_disambiguate(tmp_path):
    root = tmp_path / "notes"
    daily = root / "daily.md"
    log = root / "work" / "log.md"
    clash = root / "extra.md"
    _write(daily, "Journal")
    _write(log, "daily")
    _write(clash, "work/log")
    cfg = Config(notes_dir=str(root))
    op = distill([_candidate("work/log")], cfg)[0]
    assert op["matched_memory"]["key"] == "work/log"
    assert apply_ops([op], cfg, auto_confirm=lambda _: True)["applied"]
    assert log.read_bytes().endswith(b"replacement\n")
    assert clash.read_bytes().endswith(b"original")
    assert daily.read_bytes().endswith(b"original")

    pinned = _legacy({"key": "daily", "name": "Journal",
                      "content_sha256": hashlib.sha256(daily.read_bytes()).hexdigest()})
    assert apply_ops([pinned], cfg, auto_confirm=lambda _: True)["applied"]
    assert daily.read_bytes().endswith(b"replacement\n")


def test_same_note_key_and_display_name_not_ambiguous(tmp_path):
    root = tmp_path / "notes"
    note = root / "daily.md"
    _write(note, "daily")
    cfg = Config(notes_dir=str(root))
    op = distill([_candidate("daily")], cfg)[0]
    assert op["matched_memory"]["key"] == "daily"
    assert apply_ops([_legacy({"name": "daily"})], cfg, auto_confirm=lambda _: True)["applied"]


def test_visible_controls_and_literal_escape_spellings_distinct():
    controls = "\u202e\u2028\t\r\x1b\U000e0001"
    spelling = r"\u202e\u2028\u0009\u000d\u001b\U000e0001"
    assert _visible(controls) == spelling
    assert _visible(spelling) == spelling.replace("\\", "\\\\")
    assert _visible(controls) != _visible(spelling)
    assert _visible("caf\u00e9") == "caf\u00e9"
    # Non-BMP escaped widths distinguish a following hex digit.
    assert _visible("\U000e0001" + "0") == r"\U000e00010"


def test_review_distinguishes_literal_escapes_and_controls_in_actual_diff():
    op = {"op": "UPDATE", "name": "revision", "type": "reference"}
    old = "old\u202e\u2028\t\r\nunterminated"
    new = r"old\u202e\u2028\u0009\u000d" + "\nunterminated\n"
    report = _describe(op, Path("/synthetic/target.md"), old, new)
    assert r"-old\u202e\u2028\u0009\u000d" in report
    assert r"+old\\u202e\\u2028\\u0009\\u000d" in report
    assert "\\ No newline at end of note\n" in report
    assert "\u202e" not in report and "\u2028" not in report and "\t" not in report
    assert hashlib.sha256(old.encode("utf-8")).hexdigest() in report
    assert hashlib.sha256(new.encode("utf-8")).hexdigest() in report


def test_approved_review_sha_matches_actual_written_bytes_and_crlf_source(tmp_path, capsys):
    root = tmp_path / "notes"
    root.mkdir()
    note = root / "daily.md"
    original = b"---\r\nname: daily\r\n---\r\nold\r\n"
    note.write_bytes(original)
    cfg = Config(notes_dir=str(root))
    change = _candidate("daily")
    change["body"] = "actual \u202e and literal \\u202e\t"
    op = distill([change], cfg)[0]

    # Capture the printed review before approval; nothing is written yet.
    reports = []

    def confirm(_):
        assert note.read_bytes() == original
        reports.append(capsys.readouterr().out)
        return True

    result = apply_ops([op], cfg, auto_confirm=confirm)
    assert result["applied"] and len(reports) == 1
    review = reports[0]
    assert r"before SHA-256: " + hashlib.sha256(original).hexdigest() in review
    assert "proposed SHA-256: " + hashlib.sha256(note.read_bytes()).hexdigest() in review
    assert r"-old\u000d" in review
    assert r"+actual \u202e and literal \\u202e\u0009" in review
    assert change["body"].encode("utf-8") in note.read_bytes()


def test_legacy_saved_display_name_does_not_retarget_matching_file_key(tmp_path):
    root = tmp_path / "notes"
    original = root / "work" / "log.md"
    unrelated = root / "daily.md"
    _write(original, "daily")
    cfg = Config(notes_dir=str(root))
    saved = _legacy({"name": "daily", "path": str(original)})

    # The original note vanished after this name-only proposal was saved;
    # a different note has a root file key with the same spelling.
    _write(unrelated, "Journal")
    original.unlink()
    unchanged = unrelated.read_bytes()
    confirms = []
    result = apply_ops([saved], cfg, auto_confirm=lambda op: confirms.append(op) or True)
    assert not result["applied"] and "missing or ambiguous" in result["errors"][0]["error"]
    assert not confirms
    assert unrelated.read_bytes() == unchanged


def test_legacy_unique_display_name_still_resolves_without_key_fallback(tmp_path):
    root = tmp_path / "notes"
    original = root / "work" / "log.md"
    _write(original, "daily")
    cfg = Config(notes_dir=str(root))
    assert apply_ops([_legacy({"name": "daily"})], cfg,
                     auto_confirm=lambda _: True)["applied"]
    assert original.read_bytes().endswith(b"replacement\n")


def test_legacy_path_like_name_requires_display_match_and_no_key_collision(tmp_path):
    root = tmp_path / "notes"
    original = root / "named.md"
    unrelated = root / "work" / "log.md"
    _write(original, "work/log")
    cfg = Config(notes_dir=str(root))
    saved = _legacy({"name": "work/log"})
    # A slash in a legacy display name is not an explicit structured key.
    assert apply_ops([saved], cfg, auto_confirm=lambda _: True)["applied"]
    assert original.read_bytes().endswith(b"replacement\n")
    _write(unrelated, "Journal")
    result = apply_ops([saved], cfg, auto_confirm=lambda _: True)
    assert not result["applied"]
    unchanged = unrelated.read_bytes()
    original.unlink()
    result = apply_ops([saved], cfg, auto_confirm=lambda _: True)
    assert not result["applied"] and unrelated.read_bytes() == unchanged
