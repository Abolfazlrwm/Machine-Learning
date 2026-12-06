"""Query retrieval with optional Maximal Marginal Relevance (MMR).

Plain top-k cosine search can return near-duplicate chunks. MMR re-ranks
candidates trading relevance against diversity:

    MMR = argmax lambda * sim(query, chunk) - (1-lambda) * max sim(chunk, selected)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .chunker import Chunk
from .embedder import BaseEmbedder
from .observability import Trace
from .vector_store import VectorStore


@dataclass
class RetrievalResult:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(
        self,
        embedder: BaseEmbedder,
        store: VectorStore,
        top_k: int = 4,
        mmr_lambda: float = 0.7,
        candidate_multiplier: int = 4,
    ):
        self.embedder = embedder
        self.store = store
        self.top_k = top_k
        self.mmr_lambda = mmr_lambda
        self.candidate_multiplier = candidate_multiplier

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        trace: Trace | None = None,
    ) -> list[RetrievalResult]:
        """Embed + cosine search + optional MMR.

        ``trace`` is accepted for signature parity with
        :class:`~src.hybrid.HybridRetriever` (the dense-only path has no
        sub-stages worth timing).
        """
        k = top_k or self.top_k
        query_vec = self.embedder.embed_query(query)
        n_candidates = min(k * self.candidate_multiplier, len(self.store))
        hits = self.store.search_ids(query_vec, top_k=n_candidates)
        if not hits:
            return []
        candidates = [(self.store.chunk_at(i), score) for i, score in hits]
        if self.mmr_lambda >= 0.999 or len(candidates) <= 1:
            return [RetrievalResult(c, s) for c, s in candidates[:k]]
        # Diversity uses the vectors already in the store. Re-embedding the
        # candidate passages here cost one model forward pass per candidate
        # (16 with the defaults) on every dense query.
        cand_vectors = self.store.vectors([i for i, _ in hits])
        return self._mmr(cand_vectors, candidates, k)

    def _mmr(
        self, cand_vectors: np.ndarray, candidates: list[tuple[Chunk, float]], k: int
    ) -> list[RetrievalResult]:
        relevance = np.array([score for _, score in candidates])
        # pairwise candidate similarities, computed once (unit-norm -> dot = cosine)
        similarity = cand_vectors @ cand_vectors.T
        selected: list[int] = []
        remaining = list(range(len(candidates)))

        while remaining and len(selected) < k:
            if not selected:
                best = max(remaining, key=lambda i: relevance[i])
            else:
                redundancy = similarity[np.ix_(remaining, selected)].max(axis=1)
                mmr_scores = (
                    self.mmr_lambda * relevance[remaining] - (1 - self.mmr_lambda) * redundancy
                )
                best = remaining[int(np.argmax(mmr_scores))]
            selected.append(best)
            remaining.remove(best)

        return [RetrievalResult(candidates[i][0], candidates[i][1]) for i in selected]
