from atlas_recall.bm25 import tokenize
from atlas_recall.config import Config
from atlas_recall.lexical_cache import CACHE_VERSION
from atlas_recall.retrieval import top_pointers


def test_unicode_combining_marks_do_not_collapse_distinct_words(tmp_path, monkeypatch):
    assert tokenize("माँ") == ["माँ"]
    assert tokenize("मैं") == ["मैं"]
    assert tokenize("डेटाबेस") == ["डेटाबेस"]
    assert tokenize("cafe\u0301") == tokenize("CAFÉ") == ["café"]
    assert tokenize("数据库迁移") == ["数据", "据库", "库迁", "迁移"]
    assert tokenize("The and the API") == ["api"]
    assert CACHE_VERSION == "lexical-v2"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "mother.md").write_text("माँ", encoding="utf-8")
    (notes / "self.md").write_text("मैं", encoding="utf-8")
    cfg = Config(notes_dir=str(notes))
    assert [p["key"] for p in top_pointers("माँ", cfg)] == ["mother"]
    assert [p["key"] for p in top_pointers("मैं", cfg)] == ["self"]
    assert len(list((tmp_path / ".atlas-recall").rglob("lexical-v2/index.sqlite3"))) == 1
