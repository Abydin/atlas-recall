"""Graph and lexical indexes must not trust Windows metadata as a revision."""
from pathlib import Path
import os

import pytest

from atlas_recall import corpus, knowledge
from atlas_recall.config import Config
from atlas_recall.retrieval import top_pointers


@pytest.fixture(params=["simulated", "native"])
def windows_metadata(request, monkeypatch):
    if request.param == "native":
        if os.name != "nt":
            pytest.skip("Windows native metadata regression")
        return
    # On a POSIX host simulate a path ctime that represents creation time
    # instead of metadata change. All other identity/size/mtime fields and
    # safe-read checks remain real; the actual file bytes are changed.
    real_stat = corpus._verify_stat

    def creation_ctime(st):
        result = real_stat(st)
        return result[:3] + (123456789, result[4])

    monkeypatch.setattr(corpus, "_verify_stat", creation_ctime)
    monkeypatch.setattr(corpus, "requires_content_verification", lambda: True)


def _replace_same_size_and_mtime(note: Path, root: Path):
    before = corpus.note_fingerprint(note, root)
    st = note.stat()
    assert st.st_size == len(b"newneedle topic")
    note.write_bytes(b"newneedle topic")
    os.utime(note, ns=(st.st_atime_ns, st.st_mtime_ns))
    # This is the concrete condition that previously allowed stale reuse.
    assert corpus.note_fingerprint(note, root) == before


def test_graph_rejects_stale_generation_and_reindexes_same_metadata_edit(tmp_path, windows_metadata):
    root = (tmp_path / "notes").resolve()
    root.mkdir()
    note = root / "one.md"
    note.write_bytes(b"oldneedle topic")
    conn = knowledge.connect(tmp_path / "graph.db", notes_dir=str(root))
    try:
        knowledge.run_index_pass(conn, root, full=False)
        assert knowledge.node(conn, "one")["body"] == "oldneedle topic"
        _replace_same_size_and_mtime(note, root)
        assert knowledge.node(conn, "one") is None
        assert not knowledge.find(conn, "oldneedle")
        assert not knowledge.list_docs(conn)
        stats = knowledge.run_index_pass(conn, root, full=False)
        assert stats["changed"] == 1
        assert knowledge.node(conn, "one")["body"] == "newneedle topic"
        assert knowledge.find(conn, "newneedle")
        assert not knowledge.find(conn, "oldneedle")
    finally:
        conn.close()


def test_lexical_refresh_discover_new_terms_with_same_metadata_edit(tmp_path, windows_metadata):
    root = (tmp_path / "notes").resolve()
    root.mkdir()
    note = root / "one.md"
    note.write_bytes(b"oldneedle topic")
    cfg = Config(notes_dir=str(root))
    assert [row["key"] for row in top_pointers("oldneedle topic", cfg, cache_parent=tmp_path)] == ["one"]
    _replace_same_size_and_mtime(note, root)
    assert [row["key"] for row in top_pointers("newneedle topic", cfg, cache_parent=tmp_path)] == ["one"]
    # The stale term no longer ranks, rather than merely failing hydration.
    assert not top_pointers("oldneedle", cfg, cache_parent=tmp_path)
