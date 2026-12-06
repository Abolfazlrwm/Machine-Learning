"""Document loading: stable ids, no chunk-id collisions."""
from __future__ import annotations

from src.chunker import chunk_documents
from src.data_loader import load_documents


def test_unique_stems_keep_their_plain_doc_id(tmp_path):
    (tmp_path / "01_basics.txt").write_text("متن اول.", encoding="utf-8")
    (tmp_path / "02_deep.md").write_text("متن دوم.", encoding="utf-8")
    ids = [d.doc_id for d in load_documents(tmp_path)]
    assert ids == ["01_basics", "02_deep"]  # golden-set references stay valid


def test_colliding_stems_get_distinct_doc_and_chunk_ids(tmp_path):
    (tmp_path / "guide.txt").write_text("راهنمای نصب کتابخانه.", encoding="utf-8")
    (tmp_path / "guide.md").write_text("راهنمای استقرار مدل.", encoding="utf-8")
    docs = load_documents(tmp_path)
    assert sorted(d.doc_id for d in docs) == ["guide.md", "guide.txt"]
    assert {d.title for d in docs} == {"guide"}
    chunk_ids = [c.chunk_id for c in chunk_documents(docs)]
    assert len(chunk_ids) == len(set(chunk_ids))


def test_colliding_chunks_survive_hybrid_fusion(tmp_path):
    from src.config import RAGConfig
    from src.embedder import FakeHashEmbedder
    from src.pipeline import RAGPipeline

    data = tmp_path / "data"
    data.mkdir()
    (data / "guide.txt").write_text("نصب کتابخانه با pip انجام می‌شود.", encoding="utf-8")
    (data / "guide.md").write_text("نصب مدل روی سرور با docker انجام می‌شود.", encoding="utf-8")
    config = RAGConfig(data_dir=data, index_dir=tmp_path / "idx", embedding_backend="fake",
                       embedding_dimension=64, top_k=2, candidate_multiplier=2)
    pipeline = RAGPipeline(config, embedder=FakeHashEmbedder(64))
    pipeline.build_index()
    results = pipeline.retrieve("نصب انجام می‌شود", top_k=2)
    assert {r.chunk.doc_id for r in results} == {"guide.md", "guide.txt"}
