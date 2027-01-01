"""Claude Code UserPromptSubmit hook: bounded, best-effort local retrieval.

Returns exactly one JSON response and exits zero; a blocked filesystem,
missing config, or failed retrieval cannot erase a user's prompt.
"""
from __future__ import annotations

import json
import os
import stat
import sys
import threading
import time
from typing import Optional

from .config import Config, load_config
from .corpus import is_dataless
from .retrieval import MAX_CONTEXT_BYTES, bounded_text, format_pointer_block, top_pointers

LIVE_TIMEOUT_SECS = 2.0
MAX_RULE_BYTES = 6_000
MAX_TRIGGER_BYTES = 2_000
MAX_STDIN_CHARS = 256_000


def _call_with_timeout(fn, timeout, *args, **kwargs):
    """A daemon thread never blocks this short-lived hook on filesystem I/O."""
    if timeout <= 0:
        return None, True
    box = {}

    def _run():
        try:
            box["value"] = fn(*args, **kwargs)
        except Exception as e:
            box["error"] = e

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive():
        return None, True
    if "error" in box:
        raise box["error"]
    return box.get("value"), False


def _keyword_reminders(prompt: str, cfg: Config) -> str:
    p = (prompt or "").casefold()
    hits = []
    header = "== TRIGGERED BY THIS PROMPT =="
    for keywords, rule_line in cfg.keyword_rules:
        if not isinstance(rule_line, str) or not rule_line or rule_line in hits:
            continue
        if any(isinstance(kw, str) and kw and kw.casefold() in p for kw in keywords):
            candidate = "\n".join([header, *hits, rule_line])
            if len(candidate.encode("utf-8")) > MAX_TRIGGER_BYTES:
                print("[recall hook] WARN: some triggered rules omitted (budget)", file=sys.stderr)
                break
            hits.append(rule_line)
    return "\n".join([header, *hits]) if hits else ""


def _rules_unavailable(cfg: Config, reason: str) -> str:
    print(f"[recall hook] WARN: rules_path {cfg.rules_path!r} {reason} -- "
          "HARD RULES NOT INJECTED this turn", file=sys.stderr)
    # Keep the missing-rule warning distinct from the actual hard-rule
    # block; never present a partial rule file as complete/enforced.
    return ""


def _rules_block(cfg: Config) -> str:
    if not cfg.rules_path:
        return ""
    path = os.path.expanduser(cfg.rules_path)
    try:
        st = os.stat(path)
        if not stat.S_ISREG(st.st_mode):
            return _rules_unavailable(cfg, "not a regular file")
        if is_dataless(os.path.realpath(path)):
            return _rules_unavailable(cfg, "dataless")
        with open(path, "rb") as fh:
            raw = fh.read(MAX_RULE_BYTES + 1)
        if len(raw) > MAX_RULE_BYTES:
            # Do not silently drop later instructions or inject malformed
            # fragments of a rule. Ask client to inspect the explicit file.
            _rules_unavailable(cfg, "exceeds the hard-rule byte budget")
            return bounded_text(
                f"== RULES NOT INJECTED ==\nConfigured rules exceed the injection budget. "
                f"Read the entire configured rules file before acting: {path}",
                MAX_RULE_BYTES,
            )
        text = raw.decode("utf-8").strip()
    except (OSError, UnicodeError):
        return _rules_unavailable(cfg, "unreadable")
    if not text:
        return ""
    return f"== HARD RULES (enforced) ==\n{text}\n== END HARD RULES =="


def build_context(prompt: str, cfg: Config, timeout: float = LIVE_TIMEOUT_SECS) -> str:
    """Shared wall-clock and output budget for rules, triggers and retrieval.
    Preserve a verified rules block even if retrieval times out."""
    if not cfg.notes_dir or not isinstance(prompt, str):
        return ""
    deadline = time.monotonic() + max(0, timeout)
    blocks = []
    used = 0

    def remaining():
        return max(0.0, deadline - time.monotonic())

    def append(block):
        nonlocal used
        if block:
            size = len(block.encode("utf-8"))
            separator = 2 if blocks else 0
            if used + size + separator <= MAX_CONTEXT_BYTES:
                blocks.append(block)
                used += size + separator

    for fn, args in ((_rules_block, (cfg,)), (_keyword_reminders, (prompt, cfg))):
        try:
            block, timed_out = _call_with_timeout(fn, remaining(), *args)
            if timed_out:
                if fn is _rules_block and cfg.rules_path:
                    _rules_unavailable(cfg, "timed out")
                break
            append(block)
        except Exception:
            if fn is _rules_block and cfg.rules_path:
                _rules_unavailable(cfg, "invalid")
    if len(prompt) >= 8 and remaining() > 0:
        try:
            def live():
                return format_pointer_block(top_pointers(prompt, cfg),
                                            max_bytes=MAX_CONTEXT_BYTES - used - (2 if blocks else 0))
            block, timed_out = _call_with_timeout(live, remaining())
            if not timed_out:
                append(block)
        except Exception:
            pass
    return "\n\n".join(blocks)


def _emit(ctx: str) -> None:
    print(json.dumps({
        "hookSpecificOutput": {
            "hookEventName": "UserPromptSubmit",
            "additionalContext": ctx,
        }
    }), flush=True)


def run_hook(stdin_text: Optional[str] = None) -> int:
    try:
        raw = stdin_text if stdin_text is not None else sys.stdin.read(MAX_STDIN_CHARS + 1)
        if len(raw) > MAX_STDIN_CHARS:
            _emit("")
            return 0
        data = json.loads(raw)
        prompt = data.get("prompt", "")
        deadline = time.monotonic() + LIVE_TIMEOUT_SECS
        cfg, timed_out = _call_with_timeout(load_config, LIVE_TIMEOUT_SECS)
        ctx = "" if timed_out else build_context(prompt, cfg, max(0, deadline - time.monotonic()))
        _emit(ctx)
    except Exception:
        _emit("")
    return 0
