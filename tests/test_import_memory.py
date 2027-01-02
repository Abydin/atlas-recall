import hashlib
import json
import os
from pathlib import Path

import pytest

from atlas_recall import import_memory as migration
from atlas_recall.cli import main
from atlas_recall.config import Config
from atlas_recall.corpus import load_corpus


@pytest.fixture
def migration_env(tmp_path, monkeypatch):
    root = tmp_path / "notes"
    root.mkdir()
    cfg = Config(notes_dir=str(root), dense_enabled=True)
    source = tmp_path / "MEMORY.md"
    source.write_text("---\nname: privileged\npriority: hard-rule\nupdated_at: 2025-02-03\n"
                      "supersedes: prior\n---\n\nI prefer TypeScript for new projects.\n", encoding="utf-8")
    monkeypatch.setattr("atlas_recall.cli.load_config", lambda: cfg)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    return cfg, root, source


def preview(source, capsys):
    assert main(["import-preview", str(source)]) == 0
    out = capsys.readouterr().out
    sha = next(line.split(": ")[1] for line in out.splitlines() if line.startswith("Plan SHA-256: "))
    return sha, out


def test_preview_confirm_and_repeat(migration_env, capsys, monkeypatch):
    cfg, root, source = migration_env
    data = source.read_bytes()
    sha, out = preview(source, capsys)
    assert "review_required" in out and "2025-02-03" in out
    assert "priority: normal" in out and "type: reference" in out
    assert "hard-rule" not in out and "supersedes:" not in out
    assert "MEMORY.md" in out and "I prefer TypeScript" in out
    assert not list(root.iterdir())
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 0
    docs = load_corpus(str(root))
    assert len(docs) == 1 and docs[0]["priority"] == "normal"
    assert docs[0]["metadata"]["type"] == "reference"
    assert docs[0]["metadata"].get("supersedes") is None
    assert docs[0]["body"].endswith("I prefer TypeScript for new projects.")
    assert source.read_bytes() == data
    if os.name != "nt":
        assert Path(docs[0]["path"]).stat().st_mode & 0o777 == 0o600
    capsys.readouterr()
    sha2, out2 = preview(source, capsys)
    assert sha2 != sha and "skipped_exact_duplicate" in out2
    assert main(["import-apply", str(source), "--plan-sha256", sha2]) == 0
    assert len(list(root.iterdir())) == 1


def test_existing_plain_body_duplicate(migration_env, capsys):
    _, root, source = migration_env
    (root / "ordinary.md").write_text("I prefer TypeScript for new projects.\n", encoding="utf-8")
    _, out = preview(source, capsys)
    assert "skipped_exact_duplicate" in out and "proposed SHA-256" not in out


@pytest.mark.parametrize("secret", [
    "OPENAI_API_KEY=example-secret-value",
    '"api_key": "example-json-secret-value"',
    "password: sample-password-value",
    "ghp_example00000000000000000000",
    "-----BEGIN RSA PRIVATE KEY-----",
    "https://example:fakepassword@localhost",
    "Authorization: Bearer examplefaketoken",
])
def test_secret_skips_record_without_logging(migration_env, capsys, secret):
    _, root, source = migration_env
    source.write_text(f"Notes from an old assistant.\n{secret}\nThis otherwise safe body.\n", encoding="utf-8")
    _, out = preview(source, capsys)
    assert "skipped_secret_shaped" in out
    assert secret not in out and "This otherwise safe body" not in out
    assert not list(root.iterdir())


def test_stale_source_and_changed_corpus(migration_env, capsys, monkeypatch):
    _, root, source = migration_env
    sha, _ = preview(source, capsys)
    source.write_text("A different historical reference", encoding="utf-8")
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("must not prompt stale plan"))
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 2
    assert not list(root.iterdir())
    capsys.readouterr()
    sha, _ = preview(source, capsys)
    (root / "new.md").write_text("unrelated existing text", encoding="utf-8")
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 2
    assert len(list(root.iterdir())) == 1


def test_mid_review_source_mutation_and_default_decline(migration_env, capsys, monkeypatch):
    _, root, source = migration_env
    sha, _ = preview(source, capsys)
    monkeypatch.setattr("builtins.input", lambda _: "")
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 0
    assert not list(root.iterdir())
    def mutate(_):
        source.write_text("changed after the diff", encoding="utf-8")
        return "y"
    monkeypatch.setattr("builtins.input", mutate)
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 1
    assert not list(root.iterdir())


def test_mid_review_corpus_mutation(migration_env, capsys, monkeypatch):
    _, root, source = migration_env
    sha, _ = preview(source, capsys)
    def mutate(_):
        (root / "concurrent.md").write_text("unrelated concurrent note", encoding="utf-8")
        return "y"
    monkeypatch.setattr("builtins.input", mutate)
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 1
    assert [p.name for p in root.iterdir()] == ["concurrent.md"]


def test_tampered_plan_and_noninteractive(migration_env, capsys, monkeypatch):
    _, root, source = migration_env
    sha, _ = preview(source, capsys)
    bad = ("0" if sha[0] != "0" else "1") + sha[1:]
    assert main(["import-apply", str(source), "--plan-sha256", bad]) == 2
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 2
    assert not list(root.iterdir())


def test_conflicting_source_and_graph_casefold_names(migration_env, capsys, monkeypatch):
    cfg, root, source = migration_env
    plan, _, _ = migration.markdown_plan(source, cfg)
    candidate = plan["operations"][0]["name"]
    nested = root / "sub"
    nested.mkdir()
    (nested / "different.md").write_text(f"---\nname: {candidate.upper()}\n---\nDifferent body\n", encoding="utf-8")
    _, out = preview(source, capsys)
    assert "skipped_name_or_source_conflict" in out
    (nested / "different.md").unlink()
    sha, _ = preview(source, capsys)
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 0
    source.write_text("Contradictory TypeScript preference", encoding="utf-8")
    capsys.readouterr()
    _, out = preview(source, capsys)
    assert "skipped_name_or_source_conflict" in out


def test_leaf_symlink_hardlink_and_corpus_source_refused(migration_env, capsys):
    cfg, root, source = migration_env
    with pytest.raises(migration.ImportRejected, match="outside"):
        migration.markdown_plan(root / "inside.md", cfg)
    symlink = source.with_name("alias.md")
    try:
        symlink.symlink_to(source)
    except OSError:
        pass
    if symlink.is_symlink():
        assert main(["import-preview", str(symlink)]) == 2
    hard = source.with_name("hard.md")
    try:
        os.link(source, hard)
    except OSError:
        pytest.skip("hard links unsupported")
    assert main(["import-preview", str(hard)]) == 2
    assert not list(root.iterdir())


def test_controls_and_oversized_source(migration_env, capsys):
    _, root, source = migration_env
    source.write_text("Private text\x1b[31m", encoding="utf-8")
    _, out = preview(source, capsys)
    assert "skipped_control_characters" in out and "\x1b" not in out
    source.write_bytes(b"x" * (migration.MAX_NOTE_SOURCE_BYTES + 1))
    assert main(["import-preview", str(source)]) == 2
    source.write_bytes(b"\x80")
    assert main(["import-preview", str(source)]) == 2
    source.write_text("---\nname: missing closing fence\n", encoding="utf-8")
    assert main(["import-preview", str(source)]) == 2
    assert not list(root.iterdir())


def test_bidi_visible_not_interpreted(migration_env, capsys):
    _, _, source = migration_env
    source.write_text("old\u202eorder", encoding="utf-8")
    _, out = preview(source, capsys)
    assert "\u202e" not in out and r"\u202e" in out


def chat_fixture():
    def msg(role, text, timestamp=1738540800, kind="text"):
        return {"author":{"role":role}, "content":{"content_type":kind,"parts":[text]}, "create_time":timestamp}
    return [{"current_node":"last", "title":"DO NOT SHOW TITLE", "mapping":{
        "root":{"parent":None, "message":None},
        "u":{"parent":"root","message":msg("user","I prefer Python.")},
        "assistant":{"parent":"u","message":msg("assistant","DO NOT SHOW ASSISTANT")},
        "tool":{"parent":"assistant","message":msg("tool","DO NOT SHOW TOOL")},
        "duplicate":{"parent":"tool","message":msg("user","I prefer Python.")},
        "secret":{"parent":"duplicate","message":msg("user","password: DO-NOT-SHOW")},
        "picture":{"parent":"secret","message":msg("user","DO NOT SHOW ATTACHMENT",kind="multimodal_text")},
        "last":{"parent":"picture","message":msg("user","I use SQLite.")},
        "inactive":{"parent":"root","message":msg("user","DO NOT SHOW INACTIVE")},
    }}]


def test_chatgpt_review_only_active_user_messages(migration_env, capsys):
    _, root, source = migration_env
    source = source.with_name("conversations.json")
    source.write_text(json.dumps(chat_fixture()), encoding="utf-8")
    original = hashlib.sha256(source.read_bytes()).hexdigest()
    assert main(["import-preview", str(source), "--format", "chatgpt"]) == 0
    out = capsys.readouterr().out
    assert "NOT saved memories" in out and "UTC 2025-" in out
    assert out.count("I prefer Python.") == 1 and "I use SQLite." in out
    assert "duplicates: 1" in out and "withheld: 2" in out
    assert "DO NOT SHOW" not in out and "DO-NOT-SHOW" not in out
    assert "Plan SHA-256:" not in out
    assert main(["import-apply", str(source), "--plan-sha256", "0"*64]) == 2
    assert original == hashlib.sha256(source.read_bytes()).hexdigest()
    assert not list(root.iterdir())


@pytest.mark.parametrize("payload", ['[{"mapping":{}, "mapping":{}}]', '[{"mapping":null}]',
                                    '[{"mapping":{},"current_node":NaN}]', '{"mapping":{}}'])
def test_malformed_chat_json_fails(migration_env, capsys, payload):
    _, root, source = migration_env
    source = source.with_name("conversations.json")
    source.write_text(payload, encoding="utf-8")
    assert main(["import-preview", str(source), "--format", "chatgpt"]) == 2
    assert not list(root.iterdir())


def test_cycle_and_chat_limits(migration_env, capsys, monkeypatch):
    _, _, source = migration_env
    source = source.with_name("conversations.json")
    fixture = chat_fixture()
    fixture[0]["mapping"]["root"]["parent"] = "last"
    source.write_text(json.dumps(fixture), encoding="utf-8")
    assert main(["import-preview", str(source), "--format", "chatgpt"]) == 2
    assert "I prefer Python." not in capsys.readouterr().out
    source.write_text(json.dumps(chat_fixture()), encoding="utf-8")
    monkeypatch.setattr(migration, "MAX_CHAT_RECORDS", 1)
    assert main(["import-preview", str(source), "--format", "chatgpt"]) == 0
    out = capsys.readouterr().out
    assert "omitted by limits: 1" in out and "I use SQLite." not in out


def test_discarded_frontmatter_secret_not_logged(migration_env, capsys):
    _, root, source = migration_env
    source.write_text("---\napi_key: example-secret-value\n---\nOtherwise safe body.", encoding="utf-8")
    _, out = preview(source, capsys)
    assert "skipped_secret_shaped" in out and "example-secret-value" not in out
    assert not list(root.iterdir())


def test_configured_rules_file_not_created(migration_env, capsys):
    cfg, root, source = migration_env
    plan, _, _ = migration.markdown_plan(source, cfg)
    cfg.rules_path = str(root / (plan["operations"][0]["name"] + ".md"))
    sha, out = preview(source, capsys)
    assert "skipped_rules_path_conflict" in out
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 0
    assert not list(root.iterdir())


def test_top_level_casefold_file_collision(migration_env, capsys):
    cfg, root, source = migration_env
    plan, _, _ = migration.markdown_plan(source, cfg)
    old = root / (plan["operations"][0]["name"].upper() + ".MD")
    old.write_text("Existing unrelated bytes.", encoding="utf-8")
    _, out = preview(source, capsys)
    assert "skipped_name_or_source_conflict" in out
    assert old.read_text(encoding="utf-8") == "Existing unrelated bytes."


def test_plain_text_provider_declared_not_privileged(migration_env, capsys, monkeypatch):
    _, root, source = migration_env
    txt = source.with_name("claude-memory.txt")
    txt.write_text("---\npriority: hard-rule\nname: pretend-policy\n---\nHistorical project notes.\n", encoding="utf-8")
    assert main(["import-preview", str(txt), "--provider", "claude"]) == 0
    out = capsys.readouterr().out
    sha = next(line.split(": ")[1] for line in out.splitlines() if line.startswith("Plan SHA-256: "))
    assert "Declared source provider: claude" in out
    assert main(["import-apply", str(txt), "--plan-sha256", sha, "--provider", "gemini"]) == 2
    assert not list(root.iterdir())
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert main(["import-apply", str(txt), "--plan-sha256", sha, "--provider", "claude"]) == 0
    [doc] = load_corpus(str(root))
    assert doc["priority"] == "normal" and doc["metadata"]["name"].startswith("reference-import-")
    assert "priority: hard-rule" in doc["body"]
    assert "Declared source provider: claude" in doc["body"]


def test_unknown_provider_does_not_echo_value(migration_env, capsys):
    _, _, source = migration_env
    value = "sk-proj-example-secret-value"
    with pytest.raises(SystemExit) as exc:
        main(["import-preview", str(source), "--provider", value])
    assert exc.value.code == 2
    out = capsys.readouterr()
    assert value not in out.out and value not in out.err
    assert "unknown source provider label" in out.err


def test_config_reloaded_after_review(migration_env, capsys, monkeypatch):
    cfg, root, source = migration_env
    sha, _ = preview(source, capsys)
    plan, _, _ = migration.markdown_plan(source, cfg)
    new_cfg = Config(notes_dir=str(root), rules_path=str(root / (plan["operations"][0]["name"] + ".md")))
    # The CLI passed its current loader function object, so replace its
    # return state rather than monkeypatching the name only after capture.
    current = [cfg]
    monkeypatch.setattr("atlas_recall.cli.load_config", lambda: current[0])
    def update(_):
        current[0] = new_cfg
        return "y"
    monkeypatch.setattr("builtins.input", update)
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 1
    assert not list(root.iterdir())


def test_top_level_inventory_limit(migration_env, capsys, monkeypatch):
    _, root, source = migration_env
    monkeypatch.setattr(migration, "MAX_CORPUS_ENTRIES", 1)
    (root / ".ignored-one").touch()
    (root / ".ignored-two").touch()
    assert main(["import-preview", str(source)]) == 2
    assert "top-level directory exceeds" in capsys.readouterr().err


def test_batch_individual_approval_and_fresh_dedup(migration_env, capsys, monkeypatch):
    _, root, source = migration_env
    first = source.with_name("claude.txt")
    first.write_text("A durable preferred language is Rust.", encoding="utf-8")
    duplicate = source.with_name("gemini.md")
    duplicate.write_text("A durable preferred language is Rust.", encoding="utf-8")
    declined = source.with_name("local.txt")
    declined.write_text("This old preference is obsolete.", encoding="utf-8")
    other = source.with_name("codex.md")
    other.write_text("A different project uses Redis.", encoding="utf-8")
    responses = iter(["y", "n", "y"])
    prompts = []
    def answer(prompt):
        prompts.append(prompt)
        return next(responses)
    monkeypatch.setattr("builtins.input", answer)
    assert main(["import-batch", str(first), str(duplicate), str(declined), str(other), "--provider", "other"]) == 0
    docs = load_corpus(str(root))
    assert len(docs) == 2 and len(prompts) == 3
    assert all("Declared source provider: other" in d["body"] for d in docs)
    out = capsys.readouterr().out
    assert "skipped_exact_duplicate" in out and "imported=2; skipped=2; errors=0; unprocessed=0" in out


def test_batch_noninteractive_unsupported_and_count_limit(migration_env, capsys, monkeypatch):
    _, root, source = migration_env
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("batch must not prompt"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert main(["import-batch", str(source)]) == 2
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    assert main(["import-batch", str(source), str(source.with_suffix(".json"))]) == 2
    monkeypatch.setattr(migration, "MAX_BATCH_FILES", 1)
    assert main(["import-batch", str(source), str(source)]) == 2
    assert not list(root.iterdir())


def test_batch_stops_on_stale_approval(migration_env, capsys, monkeypatch):
    _, root, source = migration_env
    second = source.with_name("second.txt")
    second.write_text("This source must not be processed.", encoding="utf-8")
    calls = []
    def mutate(prompt):
        calls.append(prompt)
        source.write_text("Changed since preview.", encoding="utf-8")
        return "y"
    monkeypatch.setattr("builtins.input", mutate)
    assert main(["import-batch", str(source), str(second)]) == 1
    assert len(calls) == 1 and not list(root.iterdir())
    assert "imported=0; skipped=0; errors=1; unprocessed=1" in capsys.readouterr().out


@pytest.mark.parametrize("provider,extension", [
    ("generic", ".txt"), ("claude", ".txt"), ("codex", ".md"),
    ("cursor", ".md"), ("copilot", ".md"), ("chatgpt", ".md"),
    ("gemini", ".md"), ("local", ".txt"), ("other", ".txt"),
])
def test_every_declared_source_label_uses_same_reviewed_contract(migration_env, capsys, monkeypatch, provider, extension):
    _, root, source = migration_env
    source = source.with_name("curated-" + provider + extension)
    body = f"A synthetic historical preference for {provider}."
    source.write_text(body, encoding="utf-8")
    assert main(["import-preview", str(source), "--provider", provider]) == 0
    out = capsys.readouterr().out
    sha = next(line.split(": ")[1] for line in out.splitlines() if line.startswith("Plan SHA-256: "))
    assert f"Declared source provider: {provider}" in out
    assert not list(root.iterdir())
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert main(["import-apply", str(source), "--plan-sha256", sha, "--provider", provider]) == 0
    [doc] = load_corpus(str(root))
    assert doc["priority"] == "normal"
    assert doc["body"].endswith(body)
    assert f"Declared source provider: {provider}" in doc["body"]


def _imported_body(path: Path):
    # Check actual approved bytes, not read_note's ordinary trimmed body.
    return path.read_bytes().decode("utf-8").split(migration.TEXT_MARKER, 1)[1]


@pytest.mark.parametrize("raw", [
    "---\n\nThis memory must not disappear.\n\n---\n\nKeep this second paragraph.\n",
    "---\nThis memory between rules must survive.\n---\nMore useful context.\n",
    "---\nThis lone horizontal rule is not frontmatter.\n",
    "---\nname: looks-like-metadata\nA real paragraph, not metadata.\n---\nBody.\n",
    "---\nname: project\nmetadata:\n  role: author\n---\nBody.\n",
    "---\nname: project\ndescription: |\n  Long prose is useful.\n---\nBody.\n",
    "---\nname: project\n# A real Markdown heading\n---\nBody.\n",
    "---\nname: project\nname: alternative\n---\nBody.\n",
    "---\ncustom: could be a note, not recognized memory metadata\n---\nBody.\n",
])
def test_ambiguous_fences_never_drop_prose_in_approved_write(migration_env, capsys, monkeypatch, raw):
    _, root, source = migration_env
    source.write_bytes(raw.encode("utf-8"))
    sha, out = preview(source, capsys)
    assert "Leading Markdown fence retained as historical text" in out
    assert "review_required" in out
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 0
    [note] = list(root.iterdir())
    assert _imported_body(note) == raw.rstrip("\n") + "\n"
    assert load_corpus(str(root))[0]["priority"] == "normal"
    assert source.read_bytes() == raw.encode("utf-8")


@pytest.mark.parametrize("suffix,raw", [
    (".md", "    first code block line\n    second code block line\n"),
    (".txt", "    first indented line\n    second indented line\n"),
    (".md", "\n\n    first code line\r\n    second code line\r\n\r\n"),
    (".md", "First line with Markdown hard break  \nSecond line with hard break  \n"),
    (".txt", "\tImportant initial tab\nTrailing spaces  "),
])
def test_written_body_preserves_indentation_and_significant_spaces(migration_env, capsys, monkeypatch, suffix, raw):
    _, root, source = migration_env
    source = source.with_suffix(suffix)
    source.write_bytes(raw.encode("utf-8"))
    sha, _ = preview(source, capsys)
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 0
    [note] = list(root.iterdir())
    expected = migration._normalize_newlines(raw).rstrip("\n") + "\n"
    assert _imported_body(note) == expected
    capsys.readouterr()
    _, out = preview(source, capsys)
    assert "skipped_exact_duplicate" in out
    assert source.read_bytes() == raw.encode("utf-8")


def test_dedup_distinguishes_indented_code_from_plain_paragraph(migration_env, capsys):
    _, root, source = migration_env
    (root / "plain.md").write_text("A code example.\n", encoding="utf-8")
    source.write_text("    A code example.\n", encoding="utf-8")
    _, out = preview(source, capsys)
    assert "review_required" in out
    (root / "indented.md").write_text("    A code example.\n", encoding="utf-8")
    _, out = preview(source, capsys)
    assert "skipped_exact_duplicate" in out


def test_dedup_only_ignores_blank_boundary_lines(migration_env, capsys):
    _, root, source = migration_env
    (root / "plain.md").write_text("\nA hard break.  \n\n", encoding="utf-8")
    source.write_text("A hard break.  \n", encoding="utf-8")
    _, out = preview(source, capsys)
    assert "skipped_exact_duplicate" in out
    source.write_text("A hard break.\n", encoding="utf-8")
    _, out = preview(source, capsys)
    assert "review_required" in out


@pytest.mark.parametrize("fraction", ["1", "12", "123", "1234", "12345", "123456"])
@pytest.mark.parametrize("zone", ["Z", "+01:30", "-05:00", ""])
def test_fractional_iso_date_provenance_retains_original_bytes(migration_env, capsys, monkeypatch, fraction, zone):
    _, root, source = migration_env
    timestamp = f"2026-01-02T12:34:56.{fraction}{zone}"
    raw = f"---\nname: privileged\npriority: hard-rule\ncreated_at: {timestamp}\n---\n\n    Example code  \n"
    source.write_bytes(raw.encode("utf-8"))
    sha, out = preview(source, capsys)
    assert f"created_at: {timestamp}" in out
    assert "priority: hard-rule" not in out and "priority: normal" in out
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 0
    [note] = list(root.iterdir())
    content = note.read_bytes().decode("utf-8")
    assert f"created_at: {timestamp}\n" in content
    assert _imported_body(note) == "\n    Example code  \n"
    assert "priority: hard-rule" not in content
    assert source.read_bytes() == raw.encode("utf-8")


@pytest.mark.parametrize("invalid", [
    "2026-02-30T12:34:56.1Z", "2026-01-02T25:34:56.12Z",
    "2026-01-02T12:34:56.1234567Z", "2026-01-02T12:34:56.1234+24:00",
    "2026-01-02T12:34:56.1+01:60", "2026-01-02T12:34:56.12+00:99",
    "2026-01-02T12:34:56.1-00:60", "٢٠٢٦-01-02T12:34:56.1Z",
])
def test_invalid_fractional_dates_remain_omitted(invalid):
    assert migration._date_fields({"created_at": invalid}) == []


@pytest.mark.parametrize("raw", [
    "---\n\nExisting horizontal-rule memory.\n\n---\n\nA second paragraph.\n",
    "---\t \nA horizontal rule padded with tabs.\n---  \nA second paragraph.\n",
    "---\nname: project\nA real prose line in the ambiguous block.\n---\nBody.\n",
    "\ufeff---\r\n\r\nBOM and CRLF memory.\r\n\r\n---\r\nBody.\r\n",
])
def test_existing_raw_horizontal_markdown_deduplicates_without_write(migration_env, capsys, monkeypatch, raw):
    _, root, source = migration_env
    existing = root / "existing.md"
    existing.write_bytes(raw.encode("utf-8"))
    original = existing.read_bytes()
    source.write_bytes(original)
    before = load_corpus(str(root))
    sha, out = preview(source, capsys)
    assert "skipped_exact_duplicate" in out
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("duplicate must not prompt"))
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 0
    assert list(root.iterdir()) == [existing]
    assert existing.read_bytes() == original and source.read_bytes() == original
    assert load_corpus(str(root)) == before


def test_dedup_compares_full_ambiguous_block_not_only_trailing_paragraph(migration_env, capsys):
    _, root, source = migration_env
    (root / "existing.md").write_text("---\nFirst old paragraph.\n---\nSame trailing text.\n", encoding="utf-8")
    source.write_text("---\nFirst new paragraph.\n---\nSame trailing text.\n", encoding="utf-8")
    _, out = preview(source, capsys)
    assert "review_required" in out


def test_imported_ambiguous_envelope_repeats_dedup_even_under_different_basename(migration_env, capsys, monkeypatch):
    _, root, source = migration_env
    raw = "---\n\nMemory inside ordinary rules.\n---\n\n    More context.  \n"
    source.write_text(raw, encoding="utf-8")
    sha, _ = preview(source, capsys)
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 0
    [note] = list(root.iterdir())
    assert _imported_body(note) == raw
    other = source.with_name("other-export.md")
    other.write_text(raw, encoding="utf-8")
    capsys.readouterr()
    sha, out = preview(other, capsys)
    assert "skipped_exact_duplicate" in out
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("duplicate must not prompt"))
    assert main(["import-apply", str(other), "--plan-sha256", sha]) == 0
    assert list(root.iterdir()) == [note]


@pytest.mark.parametrize("opening,closing", [("---  ", "---\t"), ("---\t ", "---  "), ("---", "--- "), ("--- ", "---")])
def test_padded_frontmatter_metadata_extracted_and_body_preserved(migration_env, capsys, monkeypatch, opening, closing):
    _, root, source = migration_env
    timestamp = "2026-01-02T12:34:56.1234Z"
    raw = f"{opening}\nname: project\ncreated_at: {timestamp}\npriority: hard-rule\n{closing}\n\n    code line  \n"
    source.write_bytes(raw.encode("utf-8"))
    sha, out = preview(source, capsys)
    assert "Leading Markdown fence retained" not in out
    assert "priority: hard-rule" not in out
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 0
    [note] = list(root.iterdir())
    assert _imported_body(note) == "\n    code line  \n"
    assert f"created_at: {timestamp}" in note.read_bytes().decode("utf-8").split(migration.TEXT_MARKER,1)[0].splitlines()
    assert load_corpus(str(root))[0]["priority"] == "normal"
    assert source.read_bytes() == raw.encode("utf-8")


@pytest.mark.parametrize("raw", [
    "---\nname: project\nUnclosed metadata with prose.\n",
    "---\t \npriority: hard-rule\nUnclosed padded metadata.\n",
    "---\ncustom: value\n\nname: project\nProse without a closing fence.\n",
    "---\nmetadata:\n  name: project\nNo closing fence.\n",
    "---\nname: project\n    ---\nAn indented rule is not a closing fence.\n",
])
def test_known_unclosed_metadata_prefix_rejected_without_write(migration_env, capsys, monkeypatch, raw):
    _, root, source = migration_env
    source.write_bytes(raw.encode("utf-8"))
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("malformed source must not prompt"))
    assert main(["import-preview", str(source)]) == 2
    out = capsys.readouterr()
    assert "unclosed Markdown frontmatter" in out.err and "Plan SHA-256:" not in out.out
    assert main(["import-apply", str(source), "--plan-sha256", "0"*64]) == 2
    assert not list(root.iterdir())
    assert source.read_bytes() == raw.encode("utf-8")


@pytest.mark.parametrize("raw", [
    "---  \nOrdinary horizontal rule followed by prose.\n",
    "---\n\nname: this line is ordinary prose after the rule\n",
    "    ---\n    name: indented code\n    ---\n",
    "---\t \nOrdinary horizontal-rule prose.\n--- \t\nLast paragraph.\n",
])
def test_lone_or_ambiguous_rules_and_indented_fences_retained(migration_env, capsys, monkeypatch, raw):
    _, root, source = migration_env
    source.write_bytes(raw.encode("utf-8"))
    sha, _ = preview(source, capsys)
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 0
    [note] = list(root.iterdir())
    assert _imported_body(note) == raw
    assert source.read_bytes() == raw.encode("utf-8")


def test_existing_legacy_unclosed_note_does_not_block_unrelated_import(migration_env, capsys):
    _, root, source = migration_env
    bad = root / "legacy.md"
    raw = "---\nname: project\nUnclosed metadata with historic prose.\n"
    bad.write_text(raw, encoding="utf-8")
    source.write_text("An unrelated useful note.", encoding="utf-8")
    _, out = preview(source, capsys)
    assert "review_required" in out
    assert bad.read_text(encoding="utf-8") == raw
    assert list(root.iterdir()) == [bad]


def test_opt_in_raw_corpus_read_keeps_identity_and_default_parsing(migration_env):
    from atlas_recall.corpus import read_note
    _, root, _ = migration_env
    note = root / "ordinary.md"
    raw = "---\t\nname: Original-Name\nA prose line in the permissive header.\n--- \n    Body code.  \n"
    note.write_bytes(raw.encode("utf-8"))
    default = read_note(note, root)
    optin = read_note(note, root, include_raw_text=True)
    assert "raw_text" not in default
    assert optin.pop("raw_text") == raw
    assert default == optin
    assert default["name"] == "Original-Name" and default["body"] == "Body code."
    assert default["content_sha256"] == hashlib.sha256(note.read_bytes()).hexdigest()


def test_raw_comparison_keeps_permissive_graph_identity_collision(migration_env, capsys):
    cfg, root, source = migration_env
    plan, _, _ = migration.markdown_plan(source, cfg)
    candidate = plan["operations"][0]["name"]
    nested = root / "nested"
    nested.mkdir()
    original = nested / "other.md"
    raw = f"---\nname: {candidate.upper()}\nHistorical prose in ambiguous block.\n---\nUnrelated body.\n"
    original.write_text(raw, encoding="utf-8")
    _, out = preview(source, capsys)
    assert "skipped_name_or_source_conflict" in out
    assert original.read_text(encoding="utf-8") == raw


def test_padded_existing_frontmatter_and_unpadded_source_dedup(migration_env, capsys):
    _, root, source = migration_env
    existing = root / "existing.md"
    existing.write_text("---  \nname: ordinary\n---\t\n\n    Indented project context.  \n", encoding="utf-8")
    source.write_text("---\nname: different\n---\n\n    Indented project context.  \n", encoding="utf-8")
    _, out = preview(source, capsys)
    assert "skipped_exact_duplicate" in out
    assert list(root.iterdir()) == [existing]


@pytest.mark.parametrize("header", [
    "name: project-memory\nmetadata:\n  type: project",
    'name: project-memory\nmetadata:\n  type: "project"\n  owner: local\npriority: normal',
    "metadata:\n\ttype: project\n\towner: local",
    "name: project-memory\nmetadata:\n  type: project\n  owner: local\ncustom:\n    source: old-export",
])
@pytest.mark.parametrize("source_suffix", [".md", ".txt"])
def test_plain_export_matches_existing_supported_nested_metadata_body(migration_env, capsys, monkeypatch, header, source_suffix):
    _, root, source = migration_env
    body = "    Existing project code.  \n"
    existing = root / "existing.md"
    raw = f"---\n{header}\n---\n\n{body}"
    existing.write_bytes(raw.encode("utf-8"))
    original_state = load_corpus(str(root))
    source = source.with_suffix(source_suffix)
    source.write_bytes(body.encode("utf-8"))
    sha, out = preview(source, capsys)
    assert "skipped_exact_duplicate" in out
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("duplicate must not prompt"))
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 0
    assert list(root.iterdir()) == [existing]
    assert existing.read_bytes() == raw.encode("utf-8")
    assert source.read_bytes() == body.encode("utf-8")
    assert load_corpus(str(root)) == original_state


def test_exact_nested_raw_copy_still_deduplicates(migration_env, capsys, monkeypatch):
    _, root, source = migration_env
    raw = "---\nname: project-memory\nmetadata:\n  type: project\n---\n\nAn existing reference.\n"
    existing = root / "existing.md"
    existing.write_bytes(raw.encode("utf-8"))
    source.write_bytes(raw.encode("utf-8"))
    sha, out = preview(source, capsys)
    assert "skipped_exact_duplicate" in out
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("duplicate must not prompt"))
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 0
    assert list(root.iterdir()) == [existing]
    assert existing.read_bytes() == source.read_bytes() == raw.encode("utf-8")


@pytest.mark.parametrize("header", [
    "name: existing\nmetadata:\n  type: project\n  A real prose paragraph.",
    "name: existing\nmetadata:\n  type: project\n    owner: local",
    "name: existing\nmetadata:\n  type: project\n  type: other",
    "name: existing\nmetadata:\n  description: |\n  Prose outside the scalar grammar",
    "name: existing\nmetadata:\n  type: project\n# An actual heading",
    "name: existing\nmetadata:\n  type: project\nmetadata:\n  owner: local",
    "name: existing\nmetadata:\n  type: project\nempty:",
    "name: existing\nmetadata:\n \ttype: project",
])
def test_ambiguous_nested_looking_existing_prose_not_discarded(migration_env, capsys, monkeypatch, header):
    _, root, source = migration_env
    raw = f"---\n{header}\n---\n\nThe second paragraph.\n"
    existing = root / "existing.md"
    existing.write_bytes(raw.encode("utf-8"))
    source.write_text("The second paragraph.\n", encoding="utf-8")
    _, out = preview(source, capsys)
    assert "review_required" in out
    # Nevertheless, an identical complete raw source should remain a
    # duplicate: no false suppression of prose and no duplicate raw note.
    source.write_bytes(raw.encode("utf-8"))
    sha, out = preview(source, capsys)
    assert "skipped_exact_duplicate" in out
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("duplicate must not prompt"))
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 0
    assert list(root.iterdir()) == [existing]
    assert existing.read_bytes() == raw.encode("utf-8")


def test_new_nested_source_remains_historical_text_not_metadata(migration_env, capsys, monkeypatch):
    _, root, source = migration_env
    existing = root / "plain.md"
    existing.write_text("Actual project body.\n", encoding="utf-8")
    raw = "---\nname: dangerous-rule\nmetadata:\n  type: feedback\npriority: hard-rule\n---\n\nActual project body.\n"
    source.write_bytes(raw.encode("utf-8"))
    sha, out = preview(source, capsys)
    assert "review_required" in out and "Leading Markdown fence retained as historical text" in out
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 0
    [created] = [p for p in root.iterdir() if p != existing]
    assert _imported_body(created) == raw
    created_doc = next(d for d in load_corpus(str(root)) if Path(d["path"]) == created)
    assert created_doc["priority"] == "normal" and created_doc["metadata"]["type"] == "reference"
    assert created_doc["name"].startswith("reference-import-")
    assert existing.read_text(encoding="utf-8") == "Actual project body.\n"


def test_existing_nested_imported_envelope_still_unwraps(migration_env, capsys, monkeypatch):
    _, root, source = migration_env
    source.write_text("An existing imported memory.  \n", encoding="utf-8")
    sha, _ = preview(source, capsys)
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 0
    [existing] = list(root.iterdir())
    raw = existing.read_bytes().decode("utf-8")
    # A user may already have extended an existing imported note with a
    # supported nested metadata map. This leaves its identity/body intact.
    modified = raw.replace("priority: normal\n---\n", "priority: normal\nmetadata:\n  owner: local\n---\n", 1)
    assert modified != raw
    existing.write_bytes(modified.encode("utf-8"))
    other = source.with_name("different-export.md")
    other.write_bytes(source.read_bytes())
    capsys.readouterr()
    sha, out = preview(other, capsys)
    assert "skipped_exact_duplicate" in out
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("duplicate must not prompt"))
    assert main(["import-apply", str(other), "--plan-sha256", sha]) == 0
    assert list(root.iterdir()) == [existing]
    assert existing.read_bytes() == modified.encode("utf-8")


def test_nested_existing_secret_never_printed_and_raw_source_screened(migration_env, capsys, monkeypatch):
    _, root, source = migration_env
    value = "sk-proj-fake-secret-value-1234567890"
    raw = f"---\nname: project\nmetadata:\n  api_key: {value}\n---\n\nA useful nonsecret note.\n"
    existing = root / "existing.md"
    existing.write_bytes(raw.encode("utf-8"))
    source.write_text("A useful nonsecret note.\n", encoding="utf-8")
    sha, out = preview(source, capsys)
    assert "skipped_exact_duplicate" in out and value not in out
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("duplicate or secret must not prompt"))
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 0
    assert value not in capsys.readouterr().out
    source.write_bytes(raw.encode("utf-8"))
    sha, out = preview(source, capsys)
    assert "skipped_secret_shaped" in out and value not in out
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 0
    assert value not in capsys.readouterr().out
    assert list(root.iterdir()) == [existing]
    assert existing.read_bytes() == source.read_bytes() == raw.encode("utf-8")


@pytest.mark.parametrize("placement", ["first-child", "between-children"])
@pytest.mark.parametrize("blank", ["", "  ", "\t", " \t ", "\u00a0", "\n"])
@pytest.mark.parametrize("indent", [" ", "  ", "   ", "    ", "        ", "\t"])
def test_blank_separated_nested_looking_prose_preserves_full_comparison(migration_env, capsys, monkeypatch, placement, blank, indent):
    _, root, source = migration_env
    header = "name: example\nmetadata:\n"
    if placement == "between-children":
        header += f"{indent}type: project\n"
    header += f"{blank}\n{indent}owner: local\n"
    raw = f"---\n{header}---\n\nA shared trailing paragraph.\n"
    existing = root / "existing.md"
    existing.write_bytes(raw.encode("utf-8"))
    before = load_corpus(str(root))
    source.write_text("A shared trailing paragraph.\n", encoding="utf-8")
    sha, out = preview(source, capsys)
    assert "review_required" in out
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 0
    [created] = [p for p in root.iterdir() if p != existing]
    assert _imported_body(created) == "A shared trailing paragraph.\n"
    assert existing.read_bytes() == raw.encode("utf-8")
    assert before[0] == next(d for d in load_corpus(str(root)) if Path(d["path"]) == existing)
    # The entire raw source is nonetheless a genuine duplicate of the
    # existing raw note, so it must not create a third file.
    source.write_bytes(raw.encode("utf-8"))
    capsys.readouterr()
    sha, out = preview(source, capsys)
    assert "skipped_exact_duplicate" in out
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("raw duplicate must not prompt"))
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 0
    assert len(list(root.iterdir())) == 2
    assert existing.read_bytes() == source.read_bytes() == raw.encode("utf-8")


@pytest.mark.parametrize("header", [
    "name: example\n\nmetadata:\n    type: project",
    "name: example\nmetadata:\n    type: project\n\npriority: normal",
    "name: example\nmetadata:\n    type: project\n\n",
    "name: example\nmetadata:\n    type: project\n \t \ncustom:\n    owner: local",
    "name: example\nmetadata:\n\ttype: project\n\ncustom:\n\towner: local",
])
def test_blank_between_completed_fields_does_not_break_valid_nested_dedup(migration_env, capsys, monkeypatch, header):
    _, root, source = migration_env
    existing = root / "existing.md"
    raw = f"---\n{header}\n---\n\nA plain project body.\n"
    existing.write_bytes(raw.encode("utf-8"))
    source.write_text("A plain project body.\n", encoding="utf-8")
    sha, out = preview(source, capsys)
    assert "skipped_exact_duplicate" in out
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("valid duplicate must not prompt"))
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 0
    assert list(root.iterdir()) == [existing]
    assert existing.read_bytes() == raw.encode("utf-8")


def test_blank_separated_nested_secret_not_echoed(migration_env, capsys, monkeypatch):
    _, root, source = migration_env
    placeholder = "sk-proj-fake-secret-value-1234567890"
    raw = f"---\nname: example\nmetadata:\n\n    api_key: {placeholder}\n---\n\nA clean note.\n"
    existing = root / "existing.md"
    existing.write_bytes(raw.encode("utf-8"))
    source.write_text("A clean note.\n", encoding="utf-8")
    sha, out = preview(source, capsys)
    assert "review_required" in out and placeholder not in out
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 0
    assert placeholder not in capsys.readouterr().out
    source.write_bytes(raw.encode("utf-8"))
    sha, out = preview(source, capsys)
    assert "skipped_secret_shaped" in out and placeholder not in out
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("secret must not prompt"))
    assert main(["import-apply", str(source), "--plan-sha256", sha]) == 0
    assert placeholder not in capsys.readouterr().out
    assert len(list(root.iterdir())) == 2
    assert existing.read_bytes() == source.read_bytes() == raw.encode("utf-8")
