import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from atlas_recall.graph_output import bounded_node, bounded_rows
from atlas_recall.retrieval import MAX_CONTEXT_BYTES, MAX_NOTE_BYTES


@pytest.fixture
def graph_cli(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    links = " ".join(
        "[[" + ("x" * 1600 if i == 0 else "missing-" + "界" * 150) + str(i) + "]]"
        for i in range(70)
    )
    (notes / "main.md").write_text(
        "---\nname: main\ndescription: " + "界" * 2200 + "\n---\n"
        + "needle " + "数据库迁移 " * 20000 + links,
        encoding="utf-8",
    )
    for i in range(20):
        (notes / f"note{i}.md").write_text(
            "---\nname: note" + str(i) + "\ndescription: " + "界" * 1600
            + "\n---\nneedle document [[main]]", encoding="utf-8")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"notes_dir": str(notes)}), encoding="utf-8")
    env = {**os.environ, "HOME": str(tmp_path),
           "ATLAS_RECALL_CONFIG": str(config), "PYTHONDONTWRITEBYTECODE": "1"}

    def cli(*args, check=True):
        return subprocess.run([sys.executable, "-m", "atlas_recall.cli", *args],
                              env=env, text=True, capture_output=True, check=check)
    cli("index")
    return cli, notes


def test_graph_cli_default_node_bounded_and_explicit_full(graph_cli):
    cli, notes = graph_cli
    result = cli("node", "main")
    assert "id: main" in result.stdout
    assert "[truncated" in result.stdout
    assert len(result.stdout.encode("utf-8")) <= MAX_CONTEXT_BYTES
    assert "x" * 1024 not in result.stdout  # cannot alias clipped edge identity
    full = cli("node", "main", "--full", "--no-edges")
    assert "-- full source body --" in full.stdout
    assert "数据库迁移 " * 20000 in full.stdout
    assert len(full.stdout.encode("utf-8")) > MAX_CONTEXT_BYTES
    (notes / "main.md").write_text("changed source", encoding="utf-8")
    stale = cli("node", "main", "--full", check=False)
    assert stale.returncode != 0 and "changed source" not in stale.stdout


def test_graph_cli_json_and_text_diagnostics_bounded(graph_cli):
    cli, _ = graph_cli
    result = cli("find", "needle", "-n", "10000", "--json")
    rows = json.loads(result.stdout)
    assert isinstance(rows, list) and rows
    assert "[truncated: returned " in result.stderr
    assert "of 21 selected rows" in result.stderr
    assert any("truncated_fields" in row for row in rows)
    assert len(result.stdout.encode("utf-8")) <= MAX_CONTEXT_BYTES
    for args in (("find", "needle", "-n", "10000"), ("map", "needle", "-n", "10000"),
                 ("trace", "main"), ("verify", "--limit", "10000")):
        result = cli(*args)
        assert len(result.stdout.encode("utf-8")) <= MAX_CONTEXT_BYTES, args
        assert "[truncated" in result.stdout, args
        assert "x" * 1024 not in result.stdout
        if args[0] == "verify":
            assert "checked=" in result.stdout and "divergent=70" in result.stdout
            assert "of 70 selected divergent edges" in result.stdout


def test_graph_shared_mcp_counts_and_nested_truncation():
    rows = [
        {"id": "a", "title": "界" * 2000,
         "neighbors": [{"dst": "b" + str(i), "kind": "link",
                        "target_title": "界" * 2000, "divergent": False}
                       for i in range(100)]},
        {"id": "x" * 5000, "title": "must omit identity"},
    ]
    payload = bounded_rows("hits", rows)
    assert payload["selected_count"] == 2
    assert payload["returned_count"] == 1
    assert payload["truncated"]
    hit = payload["hits"][0]
    assert hit["neighbors_selected_count"] == 100
    assert hit["neighbors_returned_count"] == len(hit["neighbors"]) < 100
    assert len(json.dumps(payload).encode()) <= MAX_CONTEXT_BYTES
    payload = bounded_node({"id": "one", "body": "界" * 100000, "edges": []})
    assert payload["body_truncated"]
    assert len(payload["body"].encode("utf-8")) <= MAX_NOTE_BYTES
    assert len(json.dumps(payload).encode()) <= MAX_CONTEXT_BYTES
