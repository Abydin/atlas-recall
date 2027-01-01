"""Optional local dense retrieval (Chroma + Ollama).

Before querying, verify the complete source generation against the index's
manifest and all indexed identities/revisions. Valid top hits alone are
not proof of index completeness after another note is added or removed.
Markdown is authoritative; an incompatible, partial or stale index raises
so ordinary retrieval can safely use BM25 only. No remote model endpoint.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
from typing import Dict, List

from .config import Config, corpus_key, resolve_chroma_dir, resolve_config_path
from .corpus import load_corpus, safe_root

_GENERATION_SCHEMA = 2
_SHA256 = re.compile(r"[0-9a-f]{64}")


def ollama_reachable(host: str = "127.0.0.1", port: int = 11434, timeout: float = 0.2) -> bool:
    """Fast loopback reachability probe (no model call)."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _embedding_function(cfg: Config):
    from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
    return OllamaEmbeddingFunction(
        url="http://127.0.0.1:11434/api/embeddings",
        model_name=cfg.embed_model,
    )


def _manifest(cfg, docs, config_path=None):
    """Canonical SHA-256 over model, corpus/config, schema and complete
    sorted key/raw-file-digest map. The current source snapshot is the
    trust anchor, not an index's self-reported digest alone."""
    revisions = {}
    for doc in docs:
        key, digest = doc.get("key"), doc.get("content_sha256")
        if (not isinstance(key, str) or not key or key in revisions or
                not isinstance(digest, str) or not _SHA256.fullmatch(digest)):
            raise ValueError("incomplete or ambiguous source generation; reload notes")
        revisions[key] = digest
    identity = {
        "schema": _GENERATION_SCHEMA,
        "corpus": corpus_key(config_path or resolve_config_path(), str(safe_root(cfg.notes_dir))),
        "collection": cfg.collection,
        "model": cfg.embed_model,
        "notes": sorted(revisions.items()),
    }
    encoded = json.dumps(identity, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest = {
        "atlas_schema": _GENERATION_SCHEMA,
        "atlas_generation": hashlib.sha256(encoded).hexdigest(),
        "atlas_corpus": identity["corpus"],
        "atlas_model": cfg.embed_model,
        "atlas_note_count": len(revisions),
    }
    return manifest, revisions


def _collection(cfg: Config, delete_existing: bool = False, config_path: str = None, manifest=None):
    import chromadb
    chroma_dir = resolve_chroma_dir(cfg, config_path or resolve_config_path())
    if delete_existing:
        os.makedirs(chroma_dir, mode=0o700, exist_ok=True)
    elif not os.path.isdir(chroma_dir):
        raise ValueError("dense index unavailable; run recall index --dense")
    client = chromadb.PersistentClient(path=chroma_dir)
    ef = _embedding_function(cfg)
    if not delete_existing:
        return client.get_collection(cfg.collection, embedding_function=ef)
    if manifest is None:
        raise ValueError("missing dense generation manifest")
    # Chroma 0.6/1.x differ on list_collections' return objects.
    collections = client.list_collections()
    if cfg.collection in [x if isinstance(x, str) else x.name for x in collections]:
        client.delete_collection(cfg.collection)
    return client.create_collection(
        cfg.collection, embedding_function=ef,
        metadata={"hnsw:space": "cosine", **manifest},
    )


def _validate_collection(col, manifest, revisions):
    metadata = col.metadata or {}
    if any(metadata.get(key) != value for key, value in manifest.items()):
        raise ValueError("dense generation manifest is missing or stale; rebuild index")
    if col.count() != len(revisions):
        raise ValueError("dense index count does not match source generation; rebuild index")
    # Independently verify every row identity and source revision; a
    # surviving manifest plus valid top hits cannot conceal an omitted or
    # replaced non-top note. Metadata only, no documents or embeddings.
    stored = col.get(include=["metadatas"])
    ids, metas = stored.get("ids"), stored.get("metadatas")
    if not isinstance(ids, list) or not isinstance(metas, list) or len(ids) != len(metas):
        raise ValueError("dense index returned incomplete metadata; rebuild index")
    actual = {}
    for key, meta in zip(ids, metas):
        if (not isinstance(key, str) or key in actual or not isinstance(meta, dict)
                or meta.get("key") != key or not isinstance(meta.get("content_sha256"), str)):
            raise ValueError("dense index contains invalid identities; rebuild index")
        actual[key] = meta["content_sha256"]
    if actual != revisions:
        raise ValueError("dense index revisions do not match source generation; rebuild index")
    return manifest["atlas_generation"]


def validate_generation(cfg: Config, docs: List[Dict], config_path: str = None) -> str:
    """Verify the complete generation without embedding and return its digest."""
    manifest, revisions = _manifest(cfg, docs, config_path)
    col = _collection(cfg, config_path=config_path)
    return _validate_collection(col, manifest, revisions)


def index_dense(cfg: Config, config_path: str = None) -> int:
    """Build the opt-in dense index; a partial generation fails validation."""
    docs = load_corpus(cfg.notes_dir)
    manifest, revisions = _manifest(cfg, docs, config_path)
    col = _collection(cfg, delete_existing=True, config_path=config_path, manifest=manifest)
    if docs:
        ids = [d["key"] for d in docs]
        texts = [f"{d['name']}\n{d['description']}\n\n{d['body']}" for d in docs]
        metas = [
            {"key": d["key"], "name": d["name"], "description": d["description"],
             "path": d["path"], "content_sha256": d["content_sha256"]}
            for d in docs
        ]
        col.upsert(ids=ids, documents=texts, metadatas=metas)
    current, current_revisions = _manifest(cfg, load_corpus(cfg.notes_dir), config_path)
    if current != manifest or current_revisions != revisions:
        raise ValueError("source changed during dense indexing; rebuild for a current generation")
    _validate_collection(col, manifest, revisions)
    return len(revisions)


def query_dense(query: str, cfg: Config, topn: int = 15, config_path: str = None, *,
                strict_index: bool = False, docs=None) -> List[Dict]:
    """Rank only a complete source generation.

    `strict_index` is retained for callers; all calls now fail closed on
    generation mismatch. A supplied already-safe snapshot avoids rescans.
    """
    snapshot = load_corpus(cfg.notes_dir) if docs is None else docs
    manifest, revisions = _manifest(cfg, snapshot, config_path)
    col = _collection(cfg, config_path=config_path)
    _validate_collection(col, manifest, revisions)
    count = len(revisions)
    if not count:
        raise RuntimeError("empty dense index; run recall index --dense first")
    if not isinstance(topn, int) or isinstance(topn, bool) or not 1 <= topn <= 1000:
        raise ValueError("invalid dense result limit")
    limit = min(count, topn)
    res = col.query(query_texts=[query], n_results=limit)
    ids, metas, distances = res["ids"][0], res["metadatas"][0], res["distances"][0]
    if len(ids) != limit or len(metas) != limit or len(distances) != limit:
        raise ValueError("incomplete dense query result")
    if len(set(ids)) != limit or any(
        not isinstance(meta, dict) or meta.get("key") != key or
        not revisions.get(key) or meta.get("content_sha256") != revisions[key]
        for key, meta in zip(ids, metas)
    ):
        raise ValueError("dense query returned stale identity or metadata")
    # Detect changed index rows while querying, again without embedding.
    _validate_collection(col, manifest, revisions)
    return [{"key": key, "name": meta.get("name", ""), "path": meta.get("path", ""),
             "distance": distance, "content_sha256": revisions[key]}
            for key, meta, distance in zip(ids, metas, distances)]
