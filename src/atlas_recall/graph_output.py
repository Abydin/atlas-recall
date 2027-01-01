"""Shared bounded graph presentation for local CLI and MCP.

IDs and paths are exact, never clipped into aliases. Other fields may be
clipped, and rows/edges omitted, within one UTF-8/JSON response budget.
Counts describe the selected query result, not every match in the corpus.
"""
from __future__ import annotations

import json

from .retrieval import (MAX_CONTEXT_BYTES, MAX_FIELD_BYTES, MAX_NOTE_BYTES,
                        MAX_PATH_BYTES, bounded_text)

MAX_GRAPH_CHILDREN = 50
IDENTITY_FIELDS = {"id", "key", "path", "src", "dst"}


def compact_record(record):
    result = {}
    clipped = []
    for key, value in record.items():
        if isinstance(value, str):
            if key in IDENTITY_FIELDS:
                if len(value.encode("utf-8")) > MAX_PATH_BYTES:
                    return None
                result[key] = value
            elif key == "body":
                result[key] = bounded_text(value, MAX_NOTE_BYTES)
                result["body_truncated"] = result[key] != value
            else:
                result[key] = bounded_text(value, MAX_FIELD_BYTES)
                if result[key] != value:
                    clipped.append(key)
        elif isinstance(value, list):
            result[key] = []
            for item in value[:MAX_GRAPH_CHILDREN]:
                if isinstance(item, dict):
                    compact = compact_record(item)
                    if compact is not None:
                        result[key].append(compact)
            result[key + "_selected_count"] = len(value)
            result[key + "_returned_count"] = len(result[key])
            if len(result[key]) != len(value):
                result[key + "_truncated"] = True
        elif value is None or isinstance(value, (bool, int, float)):
            result[key] = value
    if clipped:
        result["truncated_fields"] = clipped
    return result


def _has_truncation(record):
    for key, value in record.items():
        if key == "truncated_fields" and value:
            return True
        if key.endswith("_truncated") and value is True:
            return True
        if isinstance(value, list) and any(isinstance(x, dict) and _has_truncation(x)
                                           for x in value):
            return True
    return False


def _fits(payload):
    return len(json.dumps(payload, ensure_ascii=True).encode()) <= MAX_CONTEXT_BYTES - 192


def _trim_children(record, fits):
    """Prefer retaining the note itself rather than an oversized edge list."""
    while not fits(record):
        lists = [key for key, value in record.items()
                 if isinstance(value, list) and value and key != "truncated_fields"]
        if not lists:
            return False
        key = max(lists, key=lambda x: len(record[x]))
        record[key].pop()
        record[key + "_returned_count"] = len(record[key])
        record[key + "_truncated"] = True
    return True


def bounded_rows(key, rows, prefix=None):
    result = dict(prefix or {})
    result[key] = []
    result["selected_count"] = len(rows)
    result["returned_count"] = 0
    truncated = False
    for row in rows:
        compact = compact_record(row)
        if compact is None or not _trim_children(
            compact, lambda value: _fits({**result, key: result[key] + [value]})
        ):
            truncated = True
            continue
        truncated |= _has_truncation(compact)
        result[key].append(compact)
        result["returned_count"] += 1
    result["truncated"] = bool(truncated or len(result[key]) != len(rows))
    return result


def bounded_node(node):
    node = compact_record(node)
    if not node:
        return {"error": "note identity exceeds response budget"}
    if not _trim_children(node, _fits):
        return {"error": "note metadata exceeds response budget; read the source note"}
    node["truncated"] = _has_truncation(node)
    return node


def diagnostic(payload, label="rows"):
    """Count diagnostic for JSON array compatibility and plain presentations."""
    shown = payload["returned_count"]
    total = payload["selected_count"]
    if payload["truncated"]:
        return f"[truncated: returned {shown} of {total} selected {label}; field or edge limits may apply]"
    return ""


def render_groups(groups, selected_count, *, prefix="", truncated=False, label="rows"):
    """Whole-row text rendering. Never cut an ID/path mid-string."""
    lines = [prefix] if prefix else []
    shown = 0
    for group in groups:
        if len("\n".join(lines + [group]).encode("utf-8")) > MAX_CONTEXT_BYTES - 192:
            truncated = True
            break
        lines.append(group)
        shown += 1
    if truncated or shown != selected_count:
        lines.append(f"[truncated: returned {shown} of {selected_count} selected {label}; field or edge limits may apply]")
    return "\n".join(lines)


def nested_diagnostic(record, key):
    selected = record.get(key + "_selected_count", len(record.get(key, [])))
    returned = record.get(key + "_returned_count", len(record.get(key, [])))
    if record.get(key + "_truncated") or selected != returned:
        return f"[truncated: returned {returned} of {selected} selected {key}]"
    return ""


def node_text(node):
    if "error" in node:
        return node["error"]
    lines = [f"id: {node['id']}", f"type: {node['type']}", f"title: {node['title']}"]
    if node.get("description"):
        lines.append(f"description: {node['description']}")
    lines.extend([f"path: {node['path']}", "", node.get("body", "")])
    if "edges" not in node:
        if node.get("truncated_fields"):
            lines.append("[truncated: note metadata clipped]")
        return "\n".join(lines)
    lines.append("\n-- 1-hop edges --")
    groups = []
    for edge in node["edges"]:
        line = f"  {edge['kind']} -> {edge['target_title']} [{edge['dst']}]"
        if edge["divergent"]:
            line += " [DIVERGENT: target missing]"
        groups.append(line)
    result = render_groups(groups, node.get("edges_selected_count", len(groups)),
                           prefix="\n".join(lines), truncated=node.get("truncated", False),
                           label="edges")
    return result


def map_group(hit):
    lines = [f"## {hit['title']}  [{hit['id']}]"]
    if hit.get("description"):
        lines.append(hit["description"])
    for nb in hit.get("neighbors", []):
        line = f"  -{nb['kind']}-> {nb['target_title']}"
        if nb["divergent"]:
            line += " [DIVERGENT]"
        lines.append(line)
    diagnostic_line = nested_diagnostic(hit, "neighbors")
    if diagnostic_line:
        lines.append(diagnostic_line)
    return "\n".join(lines) + "\n"
