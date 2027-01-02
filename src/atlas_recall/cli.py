"""
The `recall` console script. One binary, one config, one index over a
directory of markdown notes: BM25 retrieval (always on) and dense
retrieval (opt-in) feed the automatic `query`/`hook` path; the same corpus
is also indexed into a SQLite FTS5 + wikilink graph for the human `find`/
`node`/`trace`/`map`/`verify` path. Two interfaces, one engine.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path

from . import __version__
from .config import (
    Config,
    load_config,
    save_config,
    DEFAULT_CONFIG_PATH,
    resolve_config_path,
    default_corpus_dir,
)

HOOK_BLOCK = """{
  "hooks": {
    "UserPromptSubmit": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "recall hook"
          }
        ]
      }
    ]
  }
}"""


def _legacy_meta_notes_dir(legacy_path: Path):
    """Inspect a private, fully checkpointed legacy database without DDL.

    The migration caller holds its writer lock and refuses live sidecars;
    immutable read-only SQLite consequently cannot create or modify them.
    """
    try:
        conn = sqlite3.connect(legacy_path.absolute().as_uri() + "?mode=ro&immutable=1", uri=True)
        try:
            has_meta = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'meta'"
            ).fetchone()
            if not has_meta:
                return None
            row = conn.execute("SELECT value FROM meta WHERE key = 'notes_dir'").fetchone()
            return row[0] if row else None
        finally:
            conn.close()
    except sqlite3.Error:
        return None


def _migrate_legacy_db(legacy_path: Path, new_path: Path, notes_dir: str) -> bool:
    """Move only a verified private single-file index, never unsafe aliases.

    Derived indexes can be rebuilt. A broad permission, unknown ownership,
    link or active SQLite sidecar means leave the old files exactly alone.
    """
    from . import graph_storage, knowledge
    legacy_lock = new_lock = None
    try:
        legacy_path, before = graph_storage.validate(
            legacy_path, private_parent=False, require_db=True)
        if any(os.path.lexists(str(legacy_path) + suffix) for suffix in graph_storage.SIDECARS):
            raise graph_storage.UnsafeGraphStorage("legacy SQLite sidecars are present")
        # Inspect only metadata first, without creating a lock in an
        # unrelated or unverifiable legacy corpus. Recheck it after locking.
        stamped = _legacy_meta_notes_dir(legacy_path)
        if stamped is None or knowledge._normalize_notes_dir(stamped) != knowledge._normalize_notes_dir(notes_dir):
            return False
        legacy_lock = knowledge.acquire_writer_lock(legacy_path, timeout=0, private_parent=False)
        new_lock = knowledge.acquire_writer_lock(new_path, timeout=0)
        if os.path.lexists(new_path):
            return False
        if any(os.path.lexists(str(legacy_path) + suffix) for suffix in graph_storage.SIDECARS):
            raise graph_storage.UnsafeGraphStorage("legacy SQLite sidecars appeared")
        stamped = _legacy_meta_notes_dir(legacy_path)
        if stamped is None or knowledge._normalize_notes_dir(stamped) != knowledge._normalize_notes_dir(notes_dir):
            return False
        _, current = graph_storage.validate(legacy_path, private_parent=False, require_db=True)
        if (before.st_dev, before.st_ino, before.st_mtime_ns, before.st_size) != (
                current.st_dev, current.st_ino, current.st_mtime_ns, current.st_size):
            raise graph_storage.UnsafeGraphStorage("legacy index changed during migration")
        if any(os.path.lexists(str(legacy_path) + suffix) for suffix in graph_storage.SIDECARS):
            raise graph_storage.UnsafeGraphStorage("legacy SQLite sidecars appeared")
        # Same filesystem only; a no-overwrite link+unlink publication avoids
        # clobbering a separately created destination. A private source is
        # never chmodded, and its old lock is never unlinked.
        os.link(legacy_path, new_path, follow_symlinks=False)
        try:
            linked = new_path.lstat()
            source_now = legacy_path.lstat()
            if ((linked.st_dev, linked.st_ino) != (current.st_dev, current.st_ino)
                    or (source_now.st_dev, source_now.st_ino) != (current.st_dev, current.st_ino)
                    or linked.st_nlink != 2 or source_now.st_nlink != 2):
                # Only this just-created destination can be removed safely;
                # do not modify a changed source or any attacker alias.
                new_path.unlink()
                raise graph_storage.UnsafeGraphStorage("legacy identity changed while linking")
            legacy_path.unlink()
        except OSError:
            # Roll back only our own newly created alias.
            if os.path.lexists(new_path) and os.path.lexists(legacy_path) and os.path.samestat(new_path.lstat(), legacy_path.lstat()):
                new_path.unlink()
            raise
        graph_storage.validate(new_path, require_db=True)
    except (OSError, ValueError, NotImplementedError, knowledge.WriterLockBusy) as exc:
        print(f"index: legacy graph was not migrated ({type(exc).__name__}); "
              "leaving it unchanged -- run `recall index` to rebuild privately.", file=sys.stderr)
        return False
    finally:
        if new_lock is not None:
            knowledge.release_writer_lock(new_lock)
        if legacy_lock is not None:
            knowledge.release_writer_lock(legacy_lock)
    print(f"index: migrated existing private index from {legacy_path} to {new_path}", file=sys.stderr)
    return True


def _db_path(cfg: Config, config_path: str = None, migrate: bool = True) -> Path:
    """Private graph directory, separate from the lexical and dense stores.

    Older per-corpus or pre-isolation shared indexes are candidates for
    migration only after the private-owner/single-link checks pass.
    """
    config_path = config_path or resolve_config_path()
    corpus_dir = Path(default_corpus_dir(config_path, cfg.notes_dir))
    new_path = corpus_dir / "graph-v1" / "recall.db"
    if os.path.lexists(new_path) or not migrate:
        return new_path
    candidates = (corpus_dir / "recall.db",
                  Path(os.path.expanduser(cfg.chroma_dir)).parent / "recall.db")
    for legacy_path in candidates:
        if os.path.lexists(legacy_path) and legacy_path != new_path:
            if _migrate_legacy_db(legacy_path, new_path, cfg.notes_dir):
                break
            print("index: legacy graph left in place; rebuilding from current notes with `recall index`.",
                  file=sys.stderr)
    return new_path


def cmd_init(args) -> int:
    notes_dir = os.path.expanduser(args.dir)
    os.makedirs(notes_dir, exist_ok=True)
    cfg = load_config()
    cfg.notes_dir = notes_dir
    path = save_config(cfg)
    print(f"Wrote config to {path}")
    print(f"notes_dir = {notes_dir}\n")
    print("Next: recall install --client <claude-code|claude-desktop|cursor|windsurf|cline|codex>")
    print("      wires this into your AI client's config directly (merges, backs up, idempotent;")
    print("      pass --dry-run to preview first).\n")
    print("Then: recall index    (builds the search index)")
    print("      recall query \"...\"   (see what would be injected)\n")
    print("Prefer to do it by hand? Here's the raw Claude Code hook block")
    print("(paste into settings.json, merging the \"hooks\" key if one exists):\n")
    print(HOOK_BLOCK)
    return 0


def cmd_install(args) -> int:
    from .install import install

    result = install(args.client, dry_run=args.dry_run)
    print(json.dumps(result, indent=2))
    if not result.get("success"):
        return 1
    if args.dry_run:
        print("(dry run -- nothing written)", file=sys.stderr)
    elif not result.get("changed"):
        print(f"{args.client}: already installed, nothing to do", file=sys.stderr)
    return 0


def cmd_uninstall(args) -> int:
    from .install import uninstall

    result = uninstall(args.client, dry_run=args.dry_run)
    print(json.dumps(result, indent=2))
    if not result.get("success"):
        return 1
    if args.dry_run:
        print("(dry run -- nothing written)", file=sys.stderr)
    elif not result.get("changed"):
        print(f"{args.client}: not installed, nothing to do", file=sys.stderr)
    return 0


def cmd_index(args) -> int:
    cfg = load_config()
    if not cfg.notes_dir:
        print("No notes_dir configured -- run `recall init <dir>` first.", file=sys.stderr)
        return 1
    from . import knowledge

    db_path = _db_path(cfg)
    try:
        lock = knowledge.acquire_writer_lock(db_path)
    except knowledge.WriterLockBusy:
        print("index: another indexer is running, skipping", file=sys.stderr)
        return 0
    try:
        # Only explicit rebuild authorizes replacing an unreadable graph.
        corrupt = args.rebuild and knowledge.graph_is_corrupt(db_path)
        if not corrupt:
            conn = None
            try:
                conn = knowledge.connect(db_path, notes_dir=None if args.rebuild else cfg.notes_dir)
                stats = knowledge.run_index_pass(conn, Path(cfg.notes_dir),
                                                 full=args.rebuild or args.full, reset=args.rebuild)
            except sqlite3.DatabaseError as exc:
                if not args.rebuild or not knowledge.is_corrupt_sqlite(exc):
                    raise
                corrupt = True
            finally:
                if conn is not None:
                    conn.close()
        if corrupt:
            stats, backup = knowledge.recover_corrupt_graph(db_path, Path(cfg.notes_dir))
            print(f"index: recovered corrupt graph; private previous copy: {backup}", file=sys.stderr)
    finally:
        knowledge.release_writer_lock(lock)
    if stats.get("skipped_invalid_utf8"):
        print(f"index: skipped {stats['skipped_invalid_utf8']} non-UTF8 note(s)", file=sys.stderr)
    print(
        "index: discovered=%(discovered)d changed=%(changed)d unchanged=%(unchanged)d "
        "removed=%(removed)d edges_verified=%(edges_verified)d "
        "edges_divergent=%(edges_divergent)d" % stats
    )

    if args.dense:
        from . import dense as dense_mod
        try:
            n = dense_mod.index_dense(cfg)
        except ImportError:
            print(
                "index --dense: chromadb not installed -- run `pip install atlas-recall[dense]`",
                file=sys.stderr,
            )
            return 1
        except Exception as e:  # noqa: BLE001
            print(f"index --dense: failed ({type(e).__name__}: {e}) -- is `ollama serve` running "
                  f"with {cfg.embed_model} pulled?", file=sys.stderr)
            return 1
        # Only persist dense_enabled=True once the build actually succeeded --
        # flipping it on speculatively would make every later query/distill
        # call probe a Chroma collection that was never built.
        cfg.dense_enabled = True
        save_config(cfg)
        print(f"index --dense: indexed {n} notes into Chroma collection {cfg.collection!r}")
    return 0


def cmd_query(args) -> int:
    cfg = load_config()
    if not cfg.notes_dir:
        print("No notes_dir configured -- run `recall init <dir>` first.", file=sys.stderr)
        return 1
    from .retrieval import format_pointer_block, public_pointers, top_pointers

    pointers = top_pointers(" ".join(args.query), cfg)
    if args.json:
        print(json.dumps(public_pointers(pointers), ensure_ascii=True))
    else:
        print(format_pointer_block(pointers) or "(nothing cleared the admission floor)")
    return 0


def cmd_hook(args) -> int:
    from .hook import run_hook
    return run_hook()


def cmd_find(args) -> int:
    cfg = load_config()
    if not cfg.notes_dir:
        print("No notes_dir configured -- run `recall init <dir>` first.", file=sys.stderr)
        return 1
    from . import knowledge
    from .graph_output import bounded_rows, diagnostic, render_groups
    from .retrieval import clamp_count

    count = clamp_count(args.n, 50)
    query = " ".join(args.query)
    if len(query) > 4096:
        print("find: query exceeds limit", file=sys.stderr)
        return 2
    conn = None
    try:
        if count:
            conn = knowledge.connect(_db_path(cfg, migrate=False), notes_dir=cfg.notes_dir, read_only=True)
            rows = knowledge.find(conn, query, doc_type=args.type, n=count)
        else:
            rows = []
    except Exception:
        print("find: invalid or unavailable graph search; run recall index if needed", file=sys.stderr)
        return 2
    finally:
        if conn is not None:
            conn.close()
    payload = bounded_rows("results", rows)
    if args.json:
        # Retain the array contract; document truncation on stderr and
        # per-record truncation flags in JSON rather than breaking parsers.
        print(json.dumps(payload["results"], ensure_ascii=True))
        notice = diagnostic(payload)
        if notice:
            print(notice, file=sys.stderr)
    elif not rows:
        print("(no results)")
    else:
        groups = [f"{r['id']} | {r['type']} | {r['title']} | {r['description']} | {r['path']}"
                  for r in payload["results"]]
        print(render_groups(groups, payload["selected_count"], truncated=payload["truncated"]))
    return 0 if rows else 1


def cmd_node(args) -> int:
    cfg = load_config()
    from . import knowledge
    from .graph_output import bounded_node, node_text
    from .retrieval import MAX_PATH_BYTES

    if len(args.id.encode("utf-8")) > MAX_PATH_BYTES:
        print("node: note identity exceeds limit", file=sys.stderr)
        return 2
    conn = None
    full_body = None
    try:
        conn = knowledge.connect(_db_path(cfg, migrate=False), notes_dir=cfg.notes_dir, read_only=True)
        n = knowledge.node(conn, args.id)
        if n is None:
            print("node: not found or stale", file=sys.stderr)
            return 1
        if args.full:
            # Explicit human escape hatch: re-read the safe source note,
            # verify it matches the index revision, and only then print.
            from .corpus import read_note_text, safe_root
            row = conn.execute("SELECT hash FROM docs WHERE id=?", (n["id"],)).fetchone()
            raw, _, digest = read_note_text(Path(n["path"]), safe_root(cfg.notes_dir))
            if row is None or digest != row[0]:
                print("node: note changed; run recall index", file=sys.stderr)
                return 2
            _, full_body = knowledge.parse_frontmatter(raw)
    except Exception:
        print("node: unavailable; run recall index if needed", file=sys.stderr)
        return 2
    finally:
        if conn is not None:
            conn.close()
    if args.no_edges:
        n = {key: value for key, value in n.items() if key != "edges"}
    if args.full:
        # Metadata/edges remain bounded even on the human-only full path.
        n["body"] = ""
    payload = bounded_node(n)
    if "error" in payload:
        print(payload["error"], file=sys.stderr)
        return 2
    print(node_text(payload))
    if full_body is not None:
        print("\n-- full source body --\n" + full_body)
    return 0


def cmd_trace(args) -> int:
    cfg = load_config()
    from . import knowledge
    from .graph_output import bounded_rows, render_groups
    from .retrieval import MAX_PATH_BYTES, clamp_count

    if len(args.id.encode("utf-8")) > MAX_PATH_BYTES:
        print("trace: note identity exceeds limit", file=sys.stderr)
        return 2
    conn = None
    try:
        conn = knowledge.connect(_db_path(cfg, migrate=False), notes_dir=cfg.notes_dir, read_only=True)
        if args.id not in knowledge.safe_doc_ids(conn):
            print("trace: not found or stale", file=sys.stderr)
            return 1
        depth = clamp_count(args.depth, 3)
        rows = knowledge.trace(conn, args.id, depth=depth, kind=args.kind) if depth else []
    except Exception:
        print("trace: graph unavailable", file=sys.stderr)
        return 2
    finally:
        if conn is not None:
            conn.close()
    payload = bounded_rows("edges", rows)
    groups = []
    for r in payload["edges"]:
        indent = "  " * r["depth"]
        line = f"{indent}{r['src']} -[{r['kind']}]-> {r['target_title']}"
        if r["divergent"]:
            line += " [DIVERGENT: target missing]"
        groups.append(line)
    print(render_groups(groups, payload["selected_count"], prefix=args.id,
                        truncated=payload["truncated"], label="edges"))
    return 0


def cmd_map(args) -> int:
    cfg = load_config()
    from . import knowledge
    from .graph_output import bounded_rows, map_group, render_groups
    from .retrieval import MAX_FIELD_BYTES, bounded_text, clamp_count

    topic = " ".join(args.topic)
    if len(topic) > 4096:
        print("map: topic exceeds limit", file=sys.stderr)
        return 2
    count = clamp_count(args.n, 20)
    conn = None
    try:
        if count:
            conn = knowledge.connect(_db_path(cfg, migrate=False), notes_dir=cfg.notes_dir, read_only=True)
            result = knowledge.map_topic(conn, topic, n=count)
        else:
            result = {"hits": []}
    except Exception:
        print("map: graph topic unavailable", file=sys.stderr)
        return 2
    finally:
        if conn is not None:
            conn.close()
    if not result["hits"]:
        print("map: no notes matched", file=sys.stderr)
        return 1
    payload = bounded_rows("hits", result["hits"])
    print(render_groups([map_group(hit) for hit in payload["hits"]],
                        payload["selected_count"], prefix=f"# {bounded_text(topic, MAX_FIELD_BYTES)}\n",
                        truncated=payload["truncated"], label="notes"))
    return 0


def cmd_verify(args) -> int:
    cfg = load_config()
    from . import knowledge
    from .graph_output import bounded_rows, render_groups
    from .retrieval import clamp_count

    limit = clamp_count(args.limit, 100)
    if not limit:
        print("verify: checked=0 divergent=0")
        return 0
    db_path = _db_path(cfg, migrate=False)
    try:
        lock = knowledge.acquire_writer_lock(db_path)
    except knowledge.WriterLockBusy:
        print("verify: another indexer is running, skipping", file=sys.stderr)
        return 2
    except Exception:
        print("verify: graph unavailable", file=sys.stderr)
        return 2
    conn = None
    try:
        check = knowledge.connect(db_path, notes_dir=cfg.notes_dir, read_only=True)
        check.close()
        conn = knowledge.connect(db_path, notes_dir=cfg.notes_dir)
        result = knowledge.verify(conn, limit=limit)
    except Exception:
        print("verify: graph unavailable; run recall index", file=sys.stderr)
        return 2
    finally:
        if conn is not None:
            conn.close()
        knowledge.release_writer_lock(lock)
    payload = bounded_rows("divergent_edges", result["divergent_edges"])
    groups = [f"  DIVERGENT: {e['src']} -[{e['kind']}]-> {e['dst']}" for e in payload["divergent_edges"]]
    print(render_groups(groups, payload["selected_count"],
                        prefix=f"verify: checked={result['checked']} divergent={result['divergent']}",
                        truncated=payload["truncated"], label="divergent edges"))
    return 0


def cmd_distill(args) -> int:
    cfg = load_config()
    if not cfg.notes_dir:
        print("No notes_dir configured -- run `recall init <dir>` first.", file=sys.stderr)
        return 1
    from .distill import distill

    raw = sys.stdin.read()
    candidates = json.loads(raw) if raw.strip() else []
    ops = distill(candidates, cfg, verbose=True)
    print(json.dumps(ops, indent=2))
    return 0


def cmd_distill_apply(args) -> int:
    cfg = load_config()
    from .apply import apply_ops

    raw = open(args.ops_file, encoding="utf-8").read() if args.ops_file else sys.stdin.read()
    ops = json.loads(raw)
    summary = apply_ops(ops, cfg)
    print(json.dumps(summary, indent=2))
    return 1 if summary["errors"] else 0


def _provider_label(value):
    from .import_memory import PROVIDERS

    if value not in PROVIDERS:
        # argparse choices otherwise echo arbitrary user input, which could
        # be a mistakenly pasted token/account identifier.
        raise argparse.ArgumentTypeError("unknown source provider label")
    return value


def cmd_import_preview(args) -> int:
    from .import_memory import chat_preview, print_preview

    if args.format == "chatgpt":
        if args.provider not in ("generic", "chatgpt"):
            print("The ChatGPT conversation format cannot be labeled another provider.", file=sys.stderr)
            return 2
        return chat_preview(args.source)
    return print_preview(args.source, load_config(), args.provider)


def cmd_import_apply(args) -> int:
    from .import_memory import apply_preview

    if not sys.stdin.isatty():
        print("import-apply requires an interactive human review.", file=sys.stderr)
        return 2
    return apply_preview(args.source, load_config(), args.plan_sha256,
                         args.provider, config_loader=load_config)


def cmd_import_batch(args) -> int:
    from .import_memory import apply_batch

    if not sys.stdin.isatty():
        print("import-batch requires interactive review of each note.", file=sys.stderr)
        return 2
    return apply_batch(args.sources, load_config(), args.provider, config_loader=load_config)


def cmd_warm(args) -> int:
    from .warmer import warm
    return warm()


def cmd_eval(args) -> int:
    """Fourth verb on the retrieval subsystem (query/hook/index/eval): a
    measurement harness over the actual query/render path, not a new
    subsystem. With no --labels, runs the built-in synthetic fixture
    corpus so the command works immediately after install, and never
    touches the user's configured notes_dir. With --labels, runs against
    the user's own configured corpus and their own labeled query set --
    see README "Measuring retrieval quality on your own notes"."""
    from . import eval as eval_mod

    if args.labels:
        cfg = load_config()
        if not cfg.notes_dir:
            print("No notes_dir configured -- run `recall init <dir>` first.", file=sys.stderr)
            return 1
        with open(args.labels, encoding="utf-8") as fh:
            raw_labels = json.load(fh)
        labels = eval_mod.parse_labels(raw_labels)
        result = eval_mod.run_eval(cfg, labels, k=args.k)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(eval_mod.format_report(result, k=args.k, source=cfg.notes_dir))
        return 2 if result["missing"] or result["ambiguous"] else 0

    import tempfile

    from .eval_fixture import LABELS, NOTES

    print(
        "No --labels given -- running the built-in synthetic fixture corpus "
        "(not your notes). Pass --labels your-labels.json to eval your own "
        "configured corpus instead.\n",
        file=sys.stderr,
    )
    with tempfile.TemporaryDirectory() as tmp:
        notes_dir = eval_mod.materialize_fixture(os.path.join(tmp, "notes"), NOTES)
        cfg = Config(notes_dir=notes_dir, dense_enabled=False)
        result = eval_mod.run_eval(cfg, LABELS, k=args.k, cache_parent=tmp)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(eval_mod.format_report(result, k=args.k, source="built-in fixture corpus"))
    return 2 if result["missing"] or result["ambiguous"] else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="recall",
        description=(
            "Deterministic markdown memory and knowledge graph for AI agents -- "
            "BM25+wikilink retrieval over your notes, an MCP server, and a Claude "
            "Code hook, all over one index."
        ),
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("init", help="configure a notes directory")
    sp.add_argument("dir", nargs="?", default=".")
    sp.set_defaults(func=cmd_init)

    from .install import CLIENTS

    sp = sub.add_parser("install", help="wire recall into an AI client's config (merges, backs up)")
    sp.add_argument("--client", required=True, choices=sorted(CLIENTS))
    sp.add_argument("--dry-run", action="store_true", help="print what would change; write nothing")
    sp.set_defaults(func=cmd_install)

    sp = sub.add_parser("uninstall", help="remove recall's entry from an AI client's config")
    sp.add_argument("--client", required=True, choices=sorted(CLIENTS))
    sp.add_argument("--dry-run", action="store_true", help="print what would change; write nothing")
    sp.set_defaults(func=cmd_uninstall)

    sp = sub.add_parser("index", help="(re)index the configured directory")
    sp.add_argument("--dense", action="store_true", help="also build the optional Chroma/Ollama dense index")
    sp.add_argument("--full", action="store_true", help="reparse every discovered doc")
    sp.add_argument("--rebuild", action="store_true", help="drop and rebuild the whole index from scratch")
    sp.set_defaults(func=cmd_index)

    sp = sub.add_parser("query", help="what would be injected for a prompt (the automatic path)")
    sp.add_argument("query", nargs="+")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_query)

    sp = sub.add_parser("hook", help="UserPromptSubmit hook entry point (reads stdin JSON)")
    sp.set_defaults(func=cmd_hook)

    sp = sub.add_parser("find", help="full-text search (the human path)")
    sp.add_argument("query", nargs="+")
    sp.add_argument("--type")
    sp.add_argument("-n", type=int, default=8)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_find)

    sp = sub.add_parser("node", help="a note plus its 1-hop edges")
    sp.add_argument("id")
    sp.add_argument("--no-edges", action="store_true")
    sp.add_argument("--full", action="store_true", help="explicit human-only full source body; default is a bounded excerpt")
    sp.set_defaults(func=cmd_node)

    sp = sub.add_parser("trace", help="follow links from a note")
    sp.add_argument("id")
    sp.add_argument("--depth", type=int, default=2)
    sp.add_argument("--kind")
    sp.set_defaults(func=cmd_trace)

    sp = sub.add_parser("map", help="the shape of a topic: search + linked neighbors")
    sp.add_argument("topic", nargs="+")
    sp.add_argument("-n", type=int, default=5)
    sp.set_defaults(func=cmd_map)

    sp = sub.add_parser("verify", help="report broken wikilinks")
    sp.add_argument("--limit", type=int, default=50)
    sp.set_defaults(func=cmd_verify)

    sp = sub.add_parser("distill", help="propose ADD/UPDATE ops from candidates on stdin (writes nothing)")
    sp.set_defaults(func=cmd_distill)

    sp = sub.add_parser("distill-apply", help="apply proposed ops, asking before every write")
    sp.add_argument("ops_file", nargs="?", help="JSON file of ops; defaults to stdin")
    sp.set_defaults(func=cmd_distill_apply)

    sp = sub.add_parser("import-preview", help="review a local Markdown/text memory or conversations JSON (writes nothing)")
    sp.add_argument("source", help="explicit local .md, .txt or conversations.json file")
    sp.add_argument("--format", choices=("notes", "markdown", "chatgpt"), default="notes",
                    help="notes (Markdown/plain text), markdown (alias), or ChatGPT conversation review only")
    sp.add_argument("--provider", type=_provider_label, metavar="PROVIDER", default="generic", help="declared source label: generic, claude, codex, cursor, copilot, chatgpt, gemini, local, other")
    sp.set_defaults(func=cmd_import_preview)

    sp = sub.add_parser("import-apply", help="apply an exact reviewed Markdown/text import as a new reference")
    sp.add_argument("source", help="same local .md or .txt file as in preview")
    sp.add_argument("--plan-sha256", required=True, help="full plan digest reported by import-preview")
    sp.add_argument("--provider", type=_provider_label, metavar="PROVIDER", default="generic", help="same provider label as preview")
    sp.set_defaults(func=cmd_import_apply)

    sp = sub.add_parser("import-batch", help="review and import explicit Markdown/text files one at a time")
    sp.add_argument("sources", nargs="+", help="up to 25 explicit .md or .txt paths")
    sp.add_argument("--provider", type=_provider_label, metavar="PROVIDER", default="generic", help="declared source label for these files")
    sp.set_defaults(func=cmd_import_batch)

    sp = sub.add_parser("warm", help="(macOS) force-materialize an evicted iCloud notes directory")
    sp.set_defaults(func=cmd_warm)

    sp = sub.add_parser(
        "eval",
        help="measure BM25/hybrid retrieval quality (built-in fixture, or --labels your own set)",
    )
    sp.add_argument(
        "--labels",
        help="JSON file of [{\"query\": ..., \"expected\": name_or_keys_or_null}, ...] pairs, "
             "evaluated against your configured notes_dir; omit to run the built-in "
             "synthetic fixture instead",
    )
    sp.add_argument("-k", type=int, default=3)
    sp.add_argument("--json", action="store_true", help="emit machine-readable metrics")
    sp.set_defaults(func=cmd_eval)

    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception as e:  # noqa: BLE001
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
