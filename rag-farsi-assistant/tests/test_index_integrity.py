"""Persisted-index integrity: stale, legacy and torn indexes are rebuilt.

Before the manifest, ``load_index`` trusted any ``meta.json``: an index built
with another embedding model crashed at query time (dimension mismatch) or,
with an equal dimension, silently retrieved with the wrong vectors; a changed
corpus kept answering from outdated chunks.
"""
from __future__ import annotations

import json
import sys

import pytest
from src.config import RAGConfig
from src.embedder import FakeHashEmbedder
from src.pipeline import RAGPipeline
from src.vector_store import IndexIntegrityError, VectorStore


@pytest.fixture(params=["faiss", "numpy"])
def backend(request, monkeypatch):
    """Run every test against both storage backends."""
    if request.param == "faiss":
        pytest.importorskip("faiss")
    else:
        monkeypatch.setitem(sys.modules, "faiss", None)  # import faiss -> ImportError
    return request.param


def _pipeline(config: RAGConfig, dimension: int | None = None) -> RAGPipeline:
    return RAGPipeline(config, embedder=FakeHashEmbedder(dimension or config.embedding_dimension))


def test_matching_index_is_reused_without_rebuild(config, backend, monkeypatch):
    _pipeline(config).build_index()
    fresh = _pipeline(config)
    monkeypatch.setattr(fresh, "build_index", lambda: pytest.fail("rebuilt a valid index"))
    assert fresh.index_status() == ("ok", "")
    fresh.ensure_index()
    assert len(fresh.store) > 0


def test_embedder_change_is_detected_and_rebuilt(config, backend):
    _pipeline(config, dimension=128).build_index()
    other = _pipeline(config, dimension=64)
    status, reason = other.index_status()
    assert status == "stale" and "dimension" in reason and "embedder" in reason
    other.ensure_index()                       # used to crash at query time
    assert other.answer("بیش‌برازش چیست؟").sources
    assert other.store.dimension == 64


def test_corpus_change_is_detected_and_rebuilt(config, backend, corpus_dir):
    _pipeline(config).build_index()
    (corpus_dir / "new_topic.txt").write_text(
        "یادگیری تقویتی با پاداش و جریمه عامل را آموزش می‌دهد.", encoding="utf-8"
    )
    fresh = _pipeline(config)
    status, reason = fresh.index_status()
    assert status == "stale" and "corpus_sha256" in reason
    fresh.ensure_index()
    assert any(c.doc_id == "new_topic" for c in fresh.store.all_chunks())


def test_edited_document_is_detected(config, backend, corpus_dir):
    _pipeline(config).build_index()
    path = corpus_dir / "ml_basics.txt"
    path.write_text(path.read_text(encoding="utf-8") + " جمله تازه.", encoding="utf-8")
    assert _pipeline(config).index_status()[0] == "stale"


def test_chunking_change_is_detected(config, backend):
    _pipeline(config).build_index()
    config.chunk_size = 300
    assert "chunk_size" in _pipeline(config).index_status()[1]


def test_legacy_index_without_manifest_is_rebuilt(config, backend):
    _pipeline(config).build_index()
    meta_file = config.index_dir / "meta.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    meta.pop("manifest")
    meta_file.write_text(json.dumps(meta), encoding="utf-8")
    fresh = _pipeline(config)
    assert fresh.index_status() == ("stale", "built by an older version (no manifest)")
    fresh.ensure_index()
    assert "manifest" in json.loads(meta_file.read_text(encoding="utf-8"))


def test_torn_index_raises_integrity_error_and_is_rebuilt(config, backend):
    _pipeline(config).build_index()
    chunks_file = config.index_dir / "chunks.json"
    chunks = json.loads(chunks_file.read_text(encoding="utf-8"))
    chunks_file.write_text(json.dumps(chunks[:-1], ensure_ascii=False), encoding="utf-8")
    with pytest.raises(IndexIntegrityError):
        VectorStore.load(config.index_dir)
    fresh = _pipeline(config)
    assert fresh.load_index() is False
    fresh.ensure_index()
    assert len(fresh.store) == len(chunks)


def test_unreadable_meta_counts_as_missing(config, backend):
    _pipeline(config).build_index()
    (config.index_dir / "meta.json").write_text("{torn", encoding="utf-8")
    assert _pipeline(config).index_status()[0] == "missing"


def test_save_is_atomic_and_leaves_no_temp_files(config, backend):
    _pipeline(config).build_index()
    leftovers = [p.name for p in config.index_dir.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


def test_numpy_built_index_loads_where_faiss_is_available(config, monkeypatch):
    pytest.importorskip("faiss")
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "faiss", None)
        _pipeline(config).build_index()       # writes vectors.npy only
    fresh = _pipeline(config)                 # faiss importable again
    assert fresh.load_index() is True
    assert fresh.answer("بیش‌برازش چیست؟").sources
