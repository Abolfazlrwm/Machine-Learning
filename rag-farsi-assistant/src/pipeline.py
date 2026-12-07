"""End-to-end RAG pipeline: index building, retrieval, grounded generation."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

from .cache import TTLCache
from .chunker import Chunk, chunk_documents
from .config import RAGConfig
from .data_loader import corpus_fingerprint, load_documents
from .embedder import BaseEmbedder, create_embedder
from .guardrails import REFUSAL_ANSWER, Detection, InjectionDetector
from .hybrid import HybridRetriever
from .llm import LLMProvider
from .observability import Trace
from .prompts import SYSTEM_PROMPT, build_user_prompt
from .query import QueryPlan, analyse_query
from .rerank import create_reranker
from .retriever import RetrievalResult, Retriever
from .semantic_cache import SemanticCache
from .vector_store import IndexIntegrityError, VectorStore

logger = logging.getLogger(__name__)

# Bump when the persisted layout or the meaning of a manifest field changes.
INDEX_FORMAT = 2


@dataclass
class Source:
    title: str
    chunk_id: str
    score: float
    snippet: str


@dataclass
class AnswerResult:
    question: str
    answer: str
    sources: list[Source] = field(default_factory=list)
    meta: dict = field(default_factory=dict)  # cache / timings / query plan


def _word_chunks(text: str, words_per_event: int = 3) -> Iterator[dict]:
    """Re-chunk a ready-made answer into small ``token`` events.

    Slice the original string, including its whitespace, rather than
    splitting and rejoining it: cached Markdown and code must replay exactly.
    """
    start = 0
    for count, word in enumerate(re.finditer(r"\S+\s*", text), start=1):
        if count % words_per_event == 0:
            yield {"type": "token", "text": text[start:word.end()]}
            start = word.end()
    if start < len(text):
        yield {"type": "token", "text": text[start:]}


class RAGPipeline:
    """Facade tying all components together.

    Components are injectable (for tests / custom setups); by default they
    are created from :class:`RAGConfig`.
    """

    def __init__(
        self,
        config: RAGConfig,
        embedder: BaseEmbedder | None = None,
        store: VectorStore | None = None,
        llm: LLMProvider | None = None,
    ):
        # Validate (and normalise, e.g. "BLOCK" -> "block") programmatic
        # configs too — RAGConfig.from_env() already does this for env vars.
        self.config = config.validate()
        self.config.ensure_dirs()
        self.embedder = embedder or create_embedder(
            config.embedding_backend,
            config.embedding_model,
            dimension=config.embedding_dimension,
        )
        self.store = store or VectorStore(dimension=self.embedder.dimension)
        self.llm = llm
        reranker = create_reranker(config.reranker) if config.reranker != "none" else None
        self.retriever: Retriever | HybridRetriever
        if config.retrieval_mode == "dense":
            self.retriever = Retriever(
                embedder=self.embedder,
                store=self.store,
                top_k=config.top_k,
                mmr_lambda=config.mmr_lambda,
                candidate_multiplier=config.candidate_multiplier,
            )
        else:
            # "sparse" (BM25 only) or "hybrid" (BM25 + dense via RRF)
            self.retriever = HybridRetriever(
                embedder=self.embedder,
                store=self.store,
                top_k=config.top_k,
                mode=config.retrieval_mode,
                rrf_k=config.rrf_k,
                candidate_multiplier=config.candidate_multiplier,
                mmr_lambda=config.mmr_lambda,
                bm25_k1=config.bm25_k1,
                bm25_b=config.bm25_b,
                reranker=reranker,
            )
        self.cache = self._new_answer_cache()
        # Prompt-injection screening (src/guardrails.py): None = disabled.
        self._detector = (
            InjectionDetector(config.injection_threshold)
            if config.guardrails != "off"
            else None
        )

    def _new_answer_cache(self) -> TTLCache | SemanticCache | None:
        cfg = self.config
        if cfg.cache_ttl <= 0:
            return None
        if cfg.semantic_cache:
            return SemanticCache(
                embedder=self.embedder,
                threshold=cfg.semantic_cache_threshold,
                maxsize=cfg.cache_maxsize,
                ttl=cfg.cache_ttl,
            )
        return TTLCache(maxsize=cfg.cache_maxsize, ttl=cfg.cache_ttl)

    def _install_store(self, store: VectorStore) -> None:
        self.store = store
        self.retriever.store = store
        # Rotate, don't clear: a stream from the old index may still be writing
        # its answer. It must only be able to write to the retired cache.
        self.cache = self._new_answer_cache()

    # --------------------------------------------------------------- index
    def index_manifest(self) -> dict:
        """Everything that determines the persisted index's contents."""
        return {
            "format": INDEX_FORMAT,
            "embedder": self.embedder.name,
            "dimension": int(self.embedder.dimension),
            "chunk_size": self.config.chunk_size,
            "chunk_overlap": self.config.chunk_overlap,
            "corpus_sha256": corpus_fingerprint(self.config.data_dir),
        }

    def build_index(self) -> dict:
        """Load documents -> chunk -> embed -> store. Returns index stats."""
        documents = load_documents(self.config.data_dir)
        chunks = chunk_documents(
            documents,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        store = VectorStore(dimension=self.embedder.dimension)
        batch = 64
        for start in range(0, len(chunks), batch):
            batch_chunks = chunks[start:start + batch]
            vectors = self.embedder.embed([c.text for c in batch_chunks])
            store.add(vectors, batch_chunks)
        store.save(self.config.index_dir, manifest=self.index_manifest())
        self._install_store(store)
        return {"documents": len(documents), "chunks": len(chunks)}

    def index_status(self) -> tuple[str, str]:
        """``("ok" | "missing" | "stale", reason)`` for the persisted index.

        An index is stale when it was built with a different embedder,
        dimension or chunking, from a different corpus, or by a version
        that wrote no manifest. Reusing it would crash at query time
        (dimension mismatch) or — worse — silently retrieve with vectors
        from another model or chunks from an outdated corpus.
        """
        meta = VectorStore.read_meta(self.config.index_dir)
        if meta is None:
            return "missing", "no index has been built yet"
        stored = meta.get("manifest")
        if not isinstance(stored, dict):
            return "stale", "built by an older version (no manifest)"
        current = self.index_manifest()
        changed = [key for key in current if stored.get(key) != current[key]]
        if changed:
            return "stale", "changed since the index was built: " + ", ".join(changed)
        return "ok", ""

    def load_index(self) -> bool:
        """Load a previously built index. Returns False if none is *usable*.

        Missing, stale and corrupt indexes all return False, so
        :meth:`ensure_index` rebuilds instead of serving wrong answers.
        """
        status, reason = self.index_status()
        if status != "ok":
            if status == "stale":
                logger.warning("stored index at %s is stale (%s); it will be rebuilt",
                               self.config.index_dir, reason)
            return False
        try:
            store = VectorStore.load(self.config.index_dir)
        except (IndexIntegrityError, OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("stored index at %s is unreadable (%s); it will be rebuilt",
                           self.config.index_dir, exc)
            return False
        self._install_store(store)
        return True

    def ensure_index(self) -> None:
        if len(self.store) == 0:
            if not self.load_index():
                self.build_index()

    # ------------------------------------------------------------- answers
    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        trace: Trace | None = None,
    ) -> list[RetrievalResult]:
        self.ensure_index()
        return self._retrieve(analyse_query(question, expand=self.config.query_expansion), top_k, trace)

    def _retrieve(
        self, plan: QueryPlan, top_k: int | None, trace: Trace | None
    ) -> list[RetrievalResult]:
        """Run retrieval with the query plan applied (see src/query.py).

        Expansion terms go to the *lexical* sub-query only; the dense
        sub-query embeds the visitor's original wording.
        """
        if not plan.expansions or not isinstance(self.retriever, HybridRetriever):
            return self.retriever.retrieve(plan.original, top_k=top_k, trace=trace)
        return self.retriever.retrieve(
            plan.expanded, top_k=top_k, trace=trace, embed_text=plan.original
        )

    def answer(
        self,
        question: str,
        top_k: int | None = None,
        trace: Trace | None = None,
    ) -> AnswerResult:
        """Guardrail policy -> the full retrieve/prompt/generate path.

        With ``guardrails="flag"`` (the default) every question is screened
        and flagged attempts keep their answer but carry
        ``result.meta["injection"]``. With ``"block"`` a flagged question
        never reaches retrieval or the LLM — the caller receives
        :data:`~src.guardrails.REFUSAL_ANSWER` plus the detection report.
        See :mod:`src.guardrails` for the policy details.
        """
        detection: Detection | None = None
        if self._detector is not None:
            detection = self._detector.detect(question)
            if detection.flagged and self.config.guardrails == "block":
                tr = trace if trace is not None else Trace()
                return self._blocked_result(question, detection, tr)

        result = self._answer_impl(question, top_k, trace)
        if detection is not None and detection.flagged:
            result.meta["injection"] = detection.to_meta()
            result.meta["guardrails"] = "flag"
        return result

    def _blocked_result(
        self, question: str, detection: Detection, tr: Trace
    ) -> AnswerResult:
        """The up-front refusal returned when ``guardrails="block"``."""
        return AnswerResult(
            question=question,
            answer=REFUSAL_ANSWER,
            sources=[],
            meta={
                "cache": "off",
                "guardrails": "block",
                "injection": detection.to_meta(),
                "timings_ms": tr.timings_ms(),
            },
        )

    # ------------------------------------------------------------- streaming
    def answer_stream(
        self,
        question: str,
        top_k: int | None = None,
        trace: Trace | None = None,
    ) -> Iterator[dict]:
        """Stream one answer as a sequence of event dicts.

        The streaming twin of :meth:`answer`: same guardrail policy, same
        cache identity, same retrieval — but the LLM reply is consumed as it
        is generated and forwarded as deltas instead of buffered. Event
        contract, in order:

        * ``{"type": "sources", "sources": [Source, ...],
          "retrieval_mode": str[, "guardrails", "injection"]}`` — grounding
          first, so a UI can render citations before the first token;
        * ``{"type": "token", "text": delta}`` — answer fragments whose
          concatenation (``"".join``) reproduces the full answer exactly,
          the same string :meth:`answer` would return and cache;
        * ``{"type": "done", "cache": str, "took_ms": int, "meta": {...}}``
          — the observability block (timings, query plan, injection report
          when flagged, cache similarity when the semantic cache hit).

        Cached, extractive and refused answers have no incremental source,
        so they are re-chunked into small word-group deltas to keep the
        progressive-rendering UX. ``"".join``-exactness still holds.
        """
        tr = trace if trace is not None else Trace()
        started = time.perf_counter()
        plan = analyse_query(question, expand=self.config.query_expansion)
        self.ensure_index()

        detection: Detection | None = None
        if self._detector is not None:
            detection = self._detector.detect(question)
            if detection.flagged and self.config.guardrails == "block":
                yield from self._blocked_stream(detection, started)
                return

        cache_state = tr.notes.get("cache", "off")
        cache = self.cache  # keep the same index generation through lookup and put
        cache_key = None
        cache_namespace = ""
        if cache is not None:
            if isinstance(cache, SemanticCache):
                cache_key = plan.normalised
                cache_namespace = self._cache_namespace(top_k)
                hit, cached, similarity = cache.lookup(
                    plan.normalised, namespace=cache_namespace
                )
            else:
                cache_key = self._cache_key(plan, top_k)
                hit, cached = cache.get(cache_key)
                similarity = None
            if hit:
                tr.note("cache", "hit")
                cache_state = "hit"
                if similarity is not None:
                    tr.note("cache_similarity", similarity)
                yield self._sources_event(list(cached[1]), detection)
                yield from _word_chunks(cached[0])
                yield self._done_event(
                    cache_state, started, tr, plan, detection, similarity
                )
                return
            tr.note("cache", "miss")
            cache_state = "miss"
        else:
            tr.note("cache", "off")
            cache_state = "off"

        with tr.span("retrieve"):
            results = self._retrieve(plan, top_k, tr)
        if not results:
            yield self._sources_event([], detection)
            yield from _word_chunks(self._empty_retrieval_answer())
            yield self._done_event(cache_state, started, tr, plan, detection)
            return

        chunks = [r.chunk for r in results]
        sources = [
            Source(
                title=r.chunk.title,
                chunk_id=r.chunk.chunk_id,
                score=round(r.score, 4),
                snippet=self._snippet(r.chunk.text),
            )
            for r in results
        ]
        # Grounding goes out before generation starts: citations render
        # while the first tokens are still in flight.
        yield self._sources_event(sources, detection)

        answer_parts: list[str] = []
        with tr.span("generate"):
            if self.llm is None:
                # Extractive fallback: one event per numbered chunk so the
                # reconstruction matches answer()'s "\n\n".join exactly
                # (separator goes *before* each chunk but the first).
                for i, chunk in enumerate(chunks, 1):
                    delta = ("\n\n" if i > 1 else "") + f"[{i}] {chunk.text}"
                    answer_parts.append(delta)
                    yield {"type": "token", "text": delta}
            else:
                user_prompt = build_user_prompt(plan.original, chunks)
                for delta in self.llm.stream(
                    SYSTEM_PROMPT, user_prompt, temperature=self.config.temperature
                ):
                    answer_parts.append(delta)
                    yield {"type": "token", "text": delta}

        if cache is not None and cache_key:
            answer_text = "".join(answer_parts)
            if isinstance(cache, SemanticCache):
                cache.put(
                    cache_key, (answer_text, sources), namespace=cache_namespace
                )
            else:
                cache.put(cache_key, (answer_text, sources))
        yield self._done_event(cache_state, started, tr, plan, detection)

    def _blocked_stream(self, detection: Detection, started: float) -> Iterator[dict]:
        """The streamed twin of :meth:`_blocked_result` (``guardrails="block"``)."""
        yield {
            "type": "sources",
            "sources": [],
            "retrieval_mode": self.config.retrieval_mode,
        }
        yield {"type": "token", "text": REFUSAL_ANSWER}
        tr = Trace()
        yield {
            "type": "done",
            "cache": "off",
            "took_ms": int((time.perf_counter() - started) * 1000),
            "meta": {
                "cache": "off",
                "guardrails": "block",
                "injection": detection.to_meta(),
                "timings_ms": tr.timings_ms(),
            },
        }

    def _sources_event(
        self, sources: list[Source], detection: Detection | None = None
    ) -> dict:
        event: dict = {
            "type": "sources",
            "sources": sources,
            "retrieval_mode": self.config.retrieval_mode,
        }
        if detection is not None and detection.flagged:
            event["guardrails"] = "flag"
            event["injection"] = detection.to_meta()
        return event

    def _done_event(
        self,
        cache_state: str,
        started: float,
        tr: Trace,
        plan: QueryPlan,
        detection: Detection | None = None,
        similarity: float | None = None,
    ) -> dict:
        meta = self._meta(tr, plan, cache_state)
        if similarity is not None:
            meta["cache_similarity"] = round(similarity, 4)
        if detection is not None and detection.flagged:
            meta["guardrails"] = "flag"
            meta["injection"] = detection.to_meta()
        return {
            "type": "done",
            "cache": cache_state,
            "took_ms": int((time.perf_counter() - started) * 1000),
            "meta": meta,
        }

    def _answer_impl(
        self,
        question: str,
        top_k: int | None = None,
        trace: Trace | None = None,
    ) -> AnswerResult:
        """Retrieve -> build prompt -> generate (or fall back to extractive).

        Pass a :class:`~src.observability.Trace` to collect stage timings;
        one is created (and returned via ``result.meta``) otherwise. When
        ``config.cache_ttl > 0`` repeated questions are served from the
        TTL/LRU cache and ``result.meta["cache"]`` says ``"hit"``.
        """
        tr = trace if trace is not None else Trace()
        plan = analyse_query(question, expand=self.config.query_expansion)
        self.ensure_index()  # index must exist before the cache key sees it

        cache = self.cache  # keep the same index generation through lookup and put
        cache_key = None
        cache_namespace = ""
        if cache is not None:
            if isinstance(cache, SemanticCache):
                cache_key = plan.normalised
                cache_namespace = self._cache_namespace(top_k)
                hit, cached, similarity = cache.lookup(
                    plan.normalised, namespace=cache_namespace
                )
            else:
                cache_key = self._cache_key(plan, top_k)
                hit, cached = cache.get(cache_key)
                similarity = None
            if hit:
                tr.note("cache", "hit")
                if similarity is not None:
                    tr.note("cache_similarity", similarity)
                meta: dict = {"cache": "hit", "timings_ms": tr.timings_ms()}
                if similarity is not None:
                    meta["cache_similarity"] = round(similarity, 4)
                return AnswerResult(
                    question=question,
                    answer=cached[0],
                    sources=list(cached[1]),
                    meta=meta,
                )
            tr.note("cache", "miss")
        else:
            tr.note("cache", "off")

        with tr.span("retrieve"):
            results = self._retrieve(plan, top_k, tr)
        if not results:
            return AnswerResult(
                question=question,
                answer=self._empty_retrieval_answer(),
                meta=self._meta(tr, plan, cache_state=tr.notes.get("cache", "off")),
            )

        chunks = [r.chunk for r in results]
        sources = [
            Source(
                title=r.chunk.title,
                chunk_id=r.chunk.chunk_id,
                score=round(r.score, 4),
                snippet=self._snippet(r.chunk.text),
            )
            for r in results
        ]
        with tr.span("generate"):
            answer_text = self._generate(plan.original, chunks)

        result = AnswerResult(
            question=question,
            answer=answer_text,
            sources=sources,
            meta=self._meta(tr, plan, tr.notes.get("cache", "off")),
        )
        if cache is not None and cache_key:
            if isinstance(cache, SemanticCache):
                cache.put(
                    cache_key,
                    (answer_text, sources),
                    namespace=cache_namespace,
                )
            else:
                cache.put(cache_key, (answer_text, sources))
        return result

    # -------------------------------------------------------------- helpers
    def _meta(self, tr: Trace, plan: QueryPlan, cache_state: str) -> dict:
        """Observability block attached to every AnswerResult."""
        meta: dict = {
            "cache": cache_state,
            "timings_ms": tr.timings_ms(),
            "query": {
                "original": plan.original,
                "expansions": plan.expansions,
                "mixed_script": plan.is_mixed,
            },
        }
        if "cache_similarity" in tr.notes:
            meta["cache_similarity"] = round(tr.notes["cache_similarity"], 4)
        return meta

    def _cache_namespace(self, top_k: int | None) -> str:
        """The settings that change the answer for a given question."""
        return "|".join(
            [
                str(top_k),
                self.config.retrieval_mode,
                self.config.reranker,
                str(self.config.query_expansion),
                self.embedder.name,
                str(len(self.store)),
            ]
        )

    def _cache_key(self, plan: QueryPlan, top_k: int | None) -> str:
        """Cache identity: folded question + the settings that change output."""
        basis = "|".join([plan.normalised, self._cache_namespace(top_k)])
        return hashlib.sha1(basis.encode("utf-8"), usedforsecurity=False).hexdigest()

    def _generate(self, question: str, chunks: list[Chunk]) -> str:
        if self.llm is None:
            # No LLM configured -> extractive fallback so the pipeline still
            # works end-to-end (useful for tests and retrieval-only runs).
            return "\n\n".join(f"[{i}] {c.text}" for i, c in enumerate(chunks, 1))
        user_prompt = build_user_prompt(question, chunks)
        return self.llm.generate(
            SYSTEM_PROMPT, user_prompt, temperature=self.config.temperature
        )

    def _empty_retrieval_answer(self) -> str:
        if len(self.store):
            return "در اسناد موجود، بخشی مرتبط با این پرسش پیدا نشد."
        return "هیچ سندی در ایندکس موجود نیست؛ اول دستور build را اجرا کن."

    def _snippet(self, text: str) -> str:
        limit = self.config.snippet_chars
        return text if len(text) <= limit else text[:limit].rstrip() + "…"

    # -------------------------------------------------------------- meta
    def stats(self) -> dict:
        docs = {c.doc_id for c in self.store.all_chunks()}
        out = {"documents": len(docs), "chunks": len(self.store),
               "backend": self.embedder.name}
        if self.cache is not None:
            out["cache"] = self.cache.stats
        return out

    def dump_stats(self) -> str:
        return json.dumps(self.stats(), ensure_ascii=False, indent=2)
