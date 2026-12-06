"""Vector store with FAISS (preferred) and pure-NumPy fallback.

Vectors are L2-normalised by the embedder, so inner product == cosine
similarity. Chunk payloads are kept in a JSON sidecar and joined by row id.

Persistence is crash-safe: every file is written to a temporary name and
atomically renamed, and ``meta.json`` — the file whose presence means "an
index exists" — is written last. Loading cross-checks the files against
each other, so a torn or hand-edited index raises :class:`IndexIntegrityError`
instead of returning wrong chunks for the right vectors.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .chunker import Chunk

_META_FILE = "meta.json"
_CHUNKS_FILE = "chunks.json"
_VECTORS_FILE = "vectors.npy"
_FAISS_FILE = "index.faiss"


class IndexIntegrityError(ValueError):
    """The files of a persisted index disagree with each other."""


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class VectorStore:
    def __init__(self, dimension: int):
        self.dimension = int(dimension)
        self._chunks: list[Chunk] = []
        self._vectors = np.zeros((0, self.dimension), dtype="float32")
        # faiss is optional; the NumPy path is a drop-in fallback
        self._faiss: Any
        self._index: Any
        try:
            import faiss  # noqa: F401

            self._faiss = faiss
            self._index = faiss.IndexFlatIP(self.dimension)
        except ImportError:
            self._faiss = None
            self._index = None

    # ------------------------------------------------------------------ add
    def add(self, embeddings: np.ndarray, chunks: list[Chunk]) -> None:
        if len(embeddings) != len(chunks):
            raise ValueError("embeddings and chunks must have the same length")
        if embeddings.size and embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dim {embeddings.shape[1]} != store dim {self.dimension}"
            )
        if self._faiss is not None:
            self._index.add(np.ascontiguousarray(embeddings, dtype="float32"))
        else:
            self._vectors = np.vstack([self._vectors, embeddings])
        self._chunks.extend(chunks)

    def __len__(self) -> int:
        return len(self._chunks)

    # --------------------------------------------------------------- search
    def search_ids(self, query_vector: np.ndarray, top_k: int = 4) -> list[tuple[int, float]]:
        """Top-k ``(row_id, score)`` pairs; row ids index :meth:`chunk_at` / :meth:`vectors`."""
        if not len(self._chunks) or top_k <= 0:
            return []
        query = np.ascontiguousarray(query_vector.reshape(1, -1), dtype="float32")
        k = min(top_k, len(self._chunks))
        if self._faiss is not None:
            scores, ids = self._index.search(query, k)
            return [(int(i), float(s)) for i, s in zip(ids[0].tolist(), scores[0].tolist()) if i >= 0]
        sims = self._vectors @ query[0]
        order = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in order]

    def search(self, query_vector: np.ndarray, top_k: int = 4) -> list[tuple[Chunk, float]]:
        return [(self._chunks[i], score) for i, score in self.search_ids(query_vector, top_k)]

    def chunk_at(self, row_id: int) -> Chunk:
        return self._chunks[row_id]

    def vectors(self, row_ids: list[int]) -> np.ndarray:
        """The stored (unit-norm) vectors for ``row_ids`` — no re-embedding needed."""
        if not row_ids:
            return np.zeros((0, self.dimension), dtype="float32")
        if self._faiss is not None:
            return np.vstack([self._index.reconstruct(int(i)) for i in row_ids]).astype("float32")
        return np.asarray(self._vectors[np.asarray(row_ids, dtype=np.int64)], dtype="float32")

    def all_chunks(self) -> list[Chunk]:
        return list(self._chunks)

    # ------------------------------------------------------------ save/load
    def save(self, index_dir: str | Path, manifest: dict | None = None) -> None:
        """Persist the index; ``manifest`` records how it was built.

        The pipeline stores the embedder, dimension, chunking settings and a
        corpus fingerprint there, and refuses to reuse an index whose
        manifest no longer matches (see ``RAGPipeline.load_index``).
        """
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_bytes(
            index_dir / _CHUNKS_FILE,
            json.dumps([c.__dict__ for c in self._chunks], ensure_ascii=False).encode("utf-8"),
        )
        if self._faiss is not None:
            tmp = index_dir / (_FAISS_FILE + ".tmp")
            self._faiss.write_index(self._index, str(tmp))
            os.replace(tmp, index_dir / _FAISS_FILE)
            (index_dir / _VECTORS_FILE).unlink(missing_ok=True)  # never leave a stale twin
        else:
            tmp = index_dir / (_VECTORS_FILE + ".tmp")
            with open(tmp, "wb") as handle:
                np.save(handle, self._vectors)
            os.replace(tmp, index_dir / _VECTORS_FILE)
            (index_dir / _FAISS_FILE).unlink(missing_ok=True)
        meta: dict[str, Any] = {"dimension": self.dimension, "count": len(self._chunks)}
        if manifest is not None:
            meta["manifest"] = manifest
        # Written last: its presence marks a complete index.
        _atomic_write_bytes(index_dir / _META_FILE, json.dumps(meta, ensure_ascii=False).encode("utf-8"))

    @staticmethod
    def read_meta(index_dir: str | Path) -> dict | None:
        """The parsed ``meta.json`` of a persisted index, or ``None``."""
        meta_file = Path(index_dir) / _META_FILE
        if not meta_file.exists():
            return None
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return meta if isinstance(meta, dict) else None

    @classmethod
    def load(cls, index_dir: str | Path) -> "VectorStore":
        index_dir = Path(index_dir)
        meta = json.loads((index_dir / _META_FILE).read_text(encoding="utf-8"))
        store = cls(dimension=meta["dimension"])
        raw_chunks = json.loads((index_dir / _CHUNKS_FILE).read_text(encoding="utf-8"))
        chunks = [Chunk(**c) for c in raw_chunks]
        if store._faiss is not None:
            index_path = index_dir / _FAISS_FILE
            if index_path.exists():
                store._index = store._faiss.read_index(str(index_path))
            else:  # index built on a machine without faiss -> load raw vectors
                vectors = np.load(index_dir / _VECTORS_FILE)
                store._index.add(np.ascontiguousarray(vectors, dtype="float32"))
            n_vectors, dim = int(store._index.ntotal), int(store._index.d)
        else:
            store._vectors = np.load(index_dir / _VECTORS_FILE)
            n_vectors, dim = store._vectors.shape[0], store._vectors.shape[1]
        if not (len(chunks) == n_vectors == int(meta.get("count", len(chunks)))):
            raise IndexIntegrityError(
                f"index files disagree: {len(chunks)} chunks, {n_vectors} vectors, "
                f"meta count {meta.get('count')}"
            )
        if dim != store.dimension:
            raise IndexIntegrityError(f"vector dim {dim} != meta dim {store.dimension}")
        store._chunks = chunks
        return store
