"""Install and exercise a freshly built wheel, with a synthetic home/corpus.

This smoke never connects to Ollama, installs agent config, or uses a real
home. Python 3.9 tests the base-only entry point's informative error;
Python 3.10+ also starts the real stdio MCP console script via its SDK.
Run: python scripts/smoke_wheel.py dist
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import venv

PRIMARY = "smoke-primary"
LINKED = "smoke-linked"
QUERY = "nebula observation"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _env(root: Path) -> dict[str, str]:
    # Never pass API keys, tokens or existing Atlas env overrides to children.
    keep = {"path", "pathext", "systemroot", "windir", "comspec", "systemdrive", "lang", "lc_all"}
    env = {k: v for k, v in os.environ.items() if k.lower() in keep}
    home = root / "home"
    home.mkdir()
    cache = root / "cache"
    cache.mkdir()
    temp = root / "temp"
    temp.mkdir()
    env.update({
        "HOME": str(home), "USERPROFILE": str(home),
        "XDG_CONFIG_HOME": str(home / "config"), "XDG_CACHE_HOME": str(cache),
        "APPDATA": str(home / "appdata"), "LOCALAPPDATA": str(home / "localappdata"),
        "ATLAS_RECALL_CONFIG": str(home / "config" / "atlas-recall.json"),
        "TMP": str(temp), "TEMP": str(temp), "TMPDIR": str(temp),
        "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
        "PIP_CONFIG_FILE": os.devnull, "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    })
    return env


def _run(executable: Path, args: list[str], root: Path, env: dict[str, str], *,
         data: str | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run([str(executable), *args], cwd=root, env=env,
                            input=data, text=True, encoding="utf-8", capture_output=True,
                            timeout=30, check=False)
    if check:
        _require(result.returncode == 0,
                 f"{executable.name} {args} failed ({result.returncode}): {result.stderr[-1200:]}")
    return result


def _executables() -> tuple[Path, Path]:
    scripts = Path(sys.executable).parent
    ext = ".exe" if os.name == "nt" else ""
    recall, mcp = scripts / ("recall" + ext), scripts / ("atlas-recall-mcp" + ext)
    _require(recall.is_file() and mcp.is_file(), "wheel did not install both console scripts")
    return recall, mcp


def _fixture(folder: Path) -> None:
    folder.mkdir()
    (folder / "smoke-primary.md").write_text(
        "---\nname: smoke-primary\ndescription: nebula observation log\npriority: high\n---\n\n"
        "The Orion nebula observation records exposure settings. See [[smoke-linked]].\n",
        encoding="utf-8",
    )
    (folder / "smoke-linked.md").write_text(
        "---\nname: smoke-linked\ndescription: optical maintenance\npriority: normal\n---\n\n"
        "Optical instruments require a clean objective lens.\n", encoding="utf-8",
    )
    (folder / "smoke-noise.md").write_text(
        "---\nname: smoke-noise\ndescription: kitchen recipe\npriority: normal\n---\n\n"
        "A bread recipe uses flour and yeast.\n", encoding="utf-8",
    )


def _contains(obj: object, text: str) -> bool:
    return text in json.dumps(obj, ensure_ascii=False)


def _tool_payload(result: object) -> dict:
    _require(not getattr(result, "isError", False), f"MCP call failed: {result}")
    payload = getattr(result, "structuredContent", None)
    if payload is None:
        # Backward-compatible with MCP SDK versions returning JSON text only.
        content = getattr(result, "content", [])
        parts = [part.text for part in content if getattr(part, "type", "") == "text"]
        _require(len(parts) == 1, "expected one MCP JSON text result")
        payload = json.loads(parts[0])
    _require(isinstance(payload, dict) and "error" not in payload,
             f"MCP returned an error/non-object payload: {payload}")
    return payload


def _review_terminal(executable: Path, args: list[str], root: Path,
                     env: dict[str, str], answers: list[str]) -> str:
    """Test the real TTY-only flow with synthetic choices (POSIX only).

    No product approval bypass: feed each fixture answer only after
    observing that note's actual review prompt in the terminal.
    """
    import pty
    import select
    import time

    master, slave = pty.openpty()
    try:
        proc = subprocess.Popen([str(executable), *args], cwd=root, env=env,
                                stdin=slave, stdout=slave, stderr=slave, close_fds=True)
    except BaseException:
        os.close(master)
        raise
    finally:
        os.close(slave)
    output = bytearray()
    sent = 0
    deadline = time.monotonic() + 20
    prompt = b"Import this exact reviewed reference? [y/N]"
    try:
        while time.monotonic() < deadline:
            if select.select([master], [], [], 0.25)[0]:
                try:
                    chunk = os.read(master, 65536)
                except OSError:
                    # PTYs can report EIO at normal child exit on Linux.
                    break
                if not chunk:
                    break
                output.extend(chunk)
                count = output.count(prompt)
                _require(count <= len(answers), "unexpected extra review prompt")
                while sent < count:
                    os.write(master, answers[sent].encode("ascii") + b"\n")
                    sent += 1
            if proc.poll() is not None and not select.select([master], [], [], 0)[0]:
                break
        _require(proc.wait(timeout=5) == 0,
                 "interactive fixture command failed: " + output.decode("utf-8", errors="replace")[-1200:])
        _require(sent == len(answers), "review prompt count mismatch")
    finally:
        os.close(master)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    return output.decode("utf-8", errors="strict")


def _exercise_imports(recall: Path, root: Path, env: dict[str, str]) -> None:
    # These are deliberately curated, synthetic local notes, not attempts
    # to emulate native provider export schemas or access a real account.
    fixtures = [
        ("claude", ".txt", "calibration", "The calibration project prefers metric dimensions."),
        ("gemini", ".md", "hydrology", "The hydrology dashboard tracks river measurements."),
        ("codex", ".md", "telemetry", "The telemetry library uses structured local event logs."),
        ("cursor", ".md", "orchard", "The orchard project's inventory is stored in SQLite."),
        ("copilot", ".md", "quartz", "The quartz catalogue uses immutable item identifiers."),
        ("chatgpt", ".txt", "embroidery", "The embroidery collection uses numbered thread colours."),
        ("local", ".txt", "volcanic", "The volcanic mapping project stores raster observations."),
        ("generic", ".md", "anemometer", "The anemometer records outdoor wind speed."),
        ("other", ".txt", "lunar", "The lunar archive groups observations by night."),
    ]
    import hashlib
    import re

    notes = root / "notes"
    notes.mkdir()
    _run(recall, ["init", str(notes)], root, env)
    source_hashes = {}
    imported = []
    for provider, extension, query, body in fixtures:
        source = root / ("curated-" + provider + extension)
        source.write_text(body + "\n", encoding="utf-8")
        source_hashes[source] = hashlib.sha256(source.read_bytes()).hexdigest()
        preview = _run(recall, ["import-preview", str(source), "--provider", provider],
                       root, env).stdout
        _require("review_required" in preview and f"Declared source provider: {provider}" in preview,
                 f"provider preview failed: {provider}")
        match = re.search(r"^Plan SHA-256: ([0-9a-f]{64})$", preview, re.MULTILINE)
        name = re.search(r"^\+name: (reference-import-[a-z0-9-]+)$", preview, re.MULTILINE)
        _require(match is not None and name is not None, f"missing plan identity: {provider}")
        _require(len(list(notes.iterdir())) == len(imported), "preview wrote a note")
        args = ["import-apply", str(source), "--provider", provider, "--plan-sha256", match.group(1)]
        denied = _run(recall, args, root, env, data="y\n", check=False)
        _require(denied.returncode == 2 and "interactive" in denied.stderr,
                 "piped affirmation unexpectedly permitted")
        if os.name == "posix":
            result = _review_terminal(recall, args, root, env, ["y"])
            _require("Imported: 1" in result, f"provider import failed: {provider}")
            imported.append((provider, name.group(1), source, query))
            _require(len(list(notes.iterdir())) == len(imported), "unexpected import note count")
    # Real ChatGPT-shaped history extraction is separate and review-only.
    history = root / "conversations.json"
    history.write_text(json.dumps([{"current_node": "a", "mapping": {
        "u": {"parent": None, "message": {"author": {"role": "user"},
               "content": {"content_type": "text", "parts": ["Synthetic review-only history."]}}},
        "a": {"parent": "u", "message": {"author": {"role": "assistant"},
               "content": {"content_type": "text", "parts": ["Do not show assistant text."]}}},
    }}]), encoding="utf-8")
    source_hashes[history] = hashlib.sha256(history.read_bytes()).hexdigest()
    review = _run(recall, ["import-preview", str(history), "--format", "chatgpt"], root, env).stdout
    _require("Synthetic review-only history." in review and "Do not show assistant text." not in review
             and "Plan SHA-256:" not in review, "history preview incorrectly produced an import")
    if os.name == "posix":
        # Multiple explicit notes, duplicate detection after earlier writes,
        # then distinct human responses to two fresh proposals.
        duplicate = root / "same-calibration.txt"
        duplicate.write_text(fixtures[0][3], encoding="utf-8")
        declined = root / "declined.txt"
        declined.write_text("This obsolete preference was not approved.", encoding="utf-8")
        accepted = root / "accepted.txt"
        accepted.write_text("The observatory tracks telescope alignment.", encoding="utf-8")
        for source in (duplicate, declined, accepted):
            source_hashes[source] = hashlib.sha256(source.read_bytes()).hexdigest()
        batch = _review_terminal(recall, ["import-batch", str(duplicate), str(declined), str(accepted),
                                         "--provider", "local"], root, env, ["n", "y"])
        _require("skipped_exact_duplicate" in batch and
                 "imported=1; skipped=2; errors=0; unprocessed=0" in batch,
                 "batch did not respect individual decisions and duplicate detection")
        _require(len(list(notes.iterdir())) == len(fixtures) + 1, "unexpected batch note count")
        _run(recall, ["index"], root, env)
        for provider, name, source, query in imported:
            result = json.loads(_run(recall, ["find", query, "--json"], root, env).stdout)
            _require(_contains(result, name), f"retrieval missed imported {provider} source")
            repeat = _run(recall, ["import-preview", str(source), "--provider", provider],
                          root, env).stdout
            _require("skipped_exact_duplicate" in repeat, f"repeat import not deduplicated: {provider}")
        print("PASS installed CLI: nine provider-label imports, individual batch decisions, index/retrieval, repeat dedup and review-only ChatGPT history")
    else:
        # Python stdlib has no portable Windows PTY/ConPTY controller.
        # Windows still executes the actual preview and stdin rejection;
        # the unit suite covers approval/write behavior with test doubles.
        print("PASS installed CLI: nine provider-label previews, piped apply rejection and review-only ChatGPT history (interactive PTY smoke POSIX only)")
    _require(all(hashlib.sha256(source.read_bytes()).hexdigest() == digest
                 for source, digest in source_hashes.items()), "source export changed during import smoke")


def _installed_import_only() -> None:
    import atlas_recall
    _require(Path(atlas_recall.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),
             "atlas_recall was not imported from the smoke virtualenv")
    recall, _ = _executables()
    with tempfile.TemporaryDirectory(prefix="recall-wheel-import-") as temp:
        root = Path(temp).resolve()
        _exercise_imports(recall, root, _env(root))


async def _exercise_mcp(mcp_exe: Path, root: Path, env: dict[str, str]) -> None:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=str(mcp_exe), args=[], env=env, cwd=str(root))
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            names = {tool.name for tool in (await session.list_tools()).tools}
            expected = {"recall_query", "recall_search", "recall_node", "recall_trace"}
            _require(expected <= names, f"missing MCP tools: {expected - names}")
            query = _tool_payload(await session.call_tool("recall_query", {"text": QUERY}))
            _require(_contains(query, PRIMARY), "MCP retrieval did not return its relevant note")
            search = _tool_payload(await session.call_tool("recall_search", {"query": "nebula"}))
            _require(_contains(search, PRIMARY), "MCP full-text search missed the indexed note")
            node = _tool_payload(await session.call_tool("recall_node", {"doc_id": PRIMARY}))
            _require(_contains(node, PRIMARY), "MCP node lookup did not return the requested note")
            trace = _tool_payload(await session.call_tool("recall_trace", {"doc_id": PRIMARY, "depth": 1}))
            _require(_contains(trace, LINKED), "MCP trace missed the indexed wikilink")


async def _mcp_with_timeout(mcp_exe: Path, root: Path, env: dict[str, str]) -> None:
    await asyncio.wait_for(_exercise_mcp(mcp_exe, root, env), timeout=45)


def _installed() -> None:
    import atlas_recall

    _require(Path(atlas_recall.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),
             "atlas_recall was not imported from the smoke virtualenv")
    version = importlib.metadata.version("atlas-recall")
    recall, mcp_exe = _executables()
    with tempfile.TemporaryDirectory(prefix="recall-wheel-fixture-") as temp:
        root = Path(temp).resolve()
        env = _env(root)
        notes = root / "notes"
        _fixture(notes)
        _require(version in _run(recall, ["--version"], root, env).stdout, "wrong CLI version")
        _run(recall, ["init", str(notes)], root, env)
        _run(recall, ["index"], root, env)
        query = json.loads(_run(recall, ["query", QUERY, "--json"], root, env).stdout)
        _require(_contains(query, PRIMARY), "wheel CLI retrieval missed the relevant note")
        found = json.loads(_run(recall, ["find", "nebula", "--json"], root, env).stdout)
        _require(_contains(found, PRIMARY), "wheel CLI FTS missed the indexed note")
        trace = _run(recall, ["trace", PRIMARY, "--depth", "1"], root, env).stdout
        _require(LINKED in trace, "wheel CLI graph trace missed the indexed wikilink")
        hook = json.loads(_run(recall, ["hook"], root, env,
                              data=json.dumps({"prompt": QUERY})).stdout)
        context = hook["hookSpecificOutput"]["additionalContext"]
        _require(PRIMARY in context, "wheel hook did not produce relevant context")
        print(f"PASS wheel {version}: CLI init/index/query/find/trace/hook")
        if sys.version_info >= (3, 10):
            asyncio.run(_mcp_with_timeout(mcp_exe, root, env))
            print("PASS real stdio MCP handshake and query/search/node/trace")
        else:
            result = _run(mcp_exe, [], root, env, check=False)
            _require(result.returncode != 0 and "requires the `mcp` extra" in result.stderr,
                     "Python 3.9 MCP entry point did not report unsupported optional dependency")
            print("PASS Python 3.9 base-only MCP entry-point diagnostic")
    _installed_import_only()


def _install_and_run(wheel: Path, wheelhouse: Path | None = None) -> None:
    # The isolated venv installs the real wheel, not an editable checkout.
    with tempfile.TemporaryDirectory(prefix="recall-wheel-install-") as temp:
        root = Path(temp).resolve()
        env = _env(root)
        target = root / "venv"
        venv.EnvBuilder(with_pip=True).create(target)
        python = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        spec = str(wheel) + ("[mcp]" if sys.version_info >= (3, 10) else "")
        source = (["--no-index", "--find-links", str(wheelhouse)] if wheelhouse
                  else ["--index-url", "https://pypi.org/simple"])
        subprocess.run([str(python), "-m", "pip", "install", "--no-input", *source, spec],
                       cwd=root, env=env, timeout=300, check=True)
        subprocess.run([str(python), "-I", str(Path(__file__).resolve()), "--installed"],
                       cwd=root, env=env, timeout=120, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", nargs="?", type=Path, help="wheel file or dist directory")
    parser.add_argument("--wheelhouse", type=Path, help="offline directory of dependency wheels")
    parser.add_argument("--installed", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--installed-import-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.installed_import_only:
        _installed_import_only()
        return
    if args.installed:
        _installed()
        return
    if not args.wheel:
        parser.error("provide wheel or dist directory")
    path = args.wheel.resolve()
    wheels = list(path.glob("atlas_recall-*.whl")) if path.is_dir() else [path]
    _require(len(wheels) == 1 and wheels[0].is_file(), "expected exactly one built wheel")
    wheelhouse = args.wheelhouse.resolve() if args.wheelhouse else None
    _require(wheelhouse is None or wheelhouse.is_dir(), "wheelhouse must be a directory")
    _install_and_run(wheels[0], wheelhouse)


if __name__ == "__main__":
    main()
