"""Central configuration for the Persian RAG assistant.

Every knob lives in one dataclass so the pipeline, CLI and Streamlit app
share the same defaults. Values can be overridden with environment
variables (RAG_*) or programmatically.
"""
from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any


def _repo_root() -> Path:
    """Project root = folder that contains src/."""
    return Path(__file__).resolve().parent.parent


_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _to_bool(raw: str) -> bool:
    """Env-style boolean: 1/true/yes/on or 0/false/no/off (case-insensitive).

    Anything else is rejected — a typo such as ``RAG_SEMANTIC_CACHE=ture``
    used to silently mean "off".
    """
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ValueError(f"expected one of {sorted(_TRUE | _FALSE)}, got {raw!r}")


# Allowed values for the string-valued knobs. Values are normalised
# (stripped + lower-cased) before checking, so RAG_GUARDRAILS=BLOCK means
# "block" — it used to compare unequal to "block" and silently run the
# weaker "flag" policy, answering prompt-injection attempts.
CHOICES: dict[str, tuple[str, ...]] = {
    "retrieval_mode": ("dense", "sparse", "hybrid"),
    "reranker": ("none", "noop", "lexical", "cross-encoder"),
    "embedding_backend": ("sentence-transformers", "fake"),
    "provider": ("ollama", "openai"),
    "guardrails": ("off", "flag", "block"),
}


@dataclass
class RAGConfig:
    # --- corpus / index -------------------------------------------------
    data_dir: Path = field(default_factory=lambda: _repo_root() / "data")
    index_dir: Path = field(default_factory=lambda: _repo_root() / "storage")

    # --- chunking -------------------------------------------------------
    chunk_size: int = 700          # max characters per chunk
    chunk_overlap: int = 150       # characters shared between neighbours

    # --- retrieval ------------------------------------------------------
    top_k: int = 4                 # chunks passed to the LLM
    candidate_multiplier: int = 4  # candidate pool = top_k * multiplier
    mmr_lambda: float = 0.7        # 1.0 = pure relevance, 0.0 = pure diversity
    # dense = embeddings+MMR | sparse = BM25 | hybrid = RRF fusion
    retrieval_mode: str = "hybrid"
    rrf_k: int = 60                # reciprocal rank fusion constant
    bm25_k1: float = 1.5           # BM25 term-frequency saturation
    bm25_b: float = 0.75           # BM25 length normalisation
    reranker: str = "none"         # none | noop | lexical | cross-encoder

    # --- embeddings -----------------------------------------------------
    # backend: "sentence-transformers" (real) or "fake" (hash-based, no deps)
    embedding_backend: str = "sentence-transformers"
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_dimension: int = 384  # only used by the "fake" backend

    # --- generation -----------------------------------------------------
    provider: str = "ollama"       # "ollama" | "openai"
    temperature: float = 0.2

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"

    # OpenAI-compatible API (OpenAI, OpenRouter, Groq, ...)
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    openai_api_key: str = ""

    # --- query understanding & caching -----------------------------------
    # Append cross-language (Persian <-> English) synonyms to the lexical
    # sub-query; the dense sub-query keeps the visitor's original wording.
    query_expansion: bool = True
    cache_ttl: float = 0.0         # seconds; 0 disables the answer cache
    cache_maxsize: int = 128       # LRU bound for the answer cache
    # Paraphrase-aware cache lookup: embed the folded question and reuse a
    # cached answer when cosine similarity >= threshold. One query embedding
    # replaces retrieval + generation, so the break-even is easily met.
    # Off by default so evaluation runs stay deterministic.
    semantic_cache: bool = False
    semantic_cache_threshold: float = 0.92

    # --- safety ----------------------------------------------------------
    # Prompt-injection screening (src/guardrails.py): "off" | "flag"
    # (answer anyway, attach meta["injection"]) | "block" (refuse up front).
    # "flag" is the default so evaluation runs keep their answers while
    # still reporting attempts; serving deployments often prefer "block".
    guardrails: str = "flag"
    injection_threshold: float = 0.6

    # --- misc -----------------------------------------------------------
    snippet_chars: int = 220       # sources preview length
    request_timeout: int = 120     # seconds for HTTP calls to LLM backends

    @classmethod
    def from_env(cls) -> "RAGConfig":
        """Build a config, reading RAG_* environment variables."""
        cfg = cls()
        env_map: dict[str, tuple[str, Callable[[str], Any]]] = {
            "RAG_DATA_DIR": ("data_dir", Path),
            "RAG_INDEX_DIR": ("index_dir", Path),
            "RAG_CHUNK_SIZE": ("chunk_size", int),
            "RAG_CHUNK_OVERLAP": ("chunk_overlap", int),
            "RAG_TOP_K": ("top_k", int),
            "RAG_MMR_LAMBDA": ("mmr_lambda", float),
            "RAG_RETRIEVAL_MODE": ("retrieval_mode", str),
            "RAG_RRF_K": ("rrf_k", int),
            "RAG_BM25_K1": ("bm25_k1", float),
            "RAG_BM25_B": ("bm25_b", float),
            "RAG_RERANKER": ("reranker", str),
            "RAG_QUERY_EXPANSION": ("query_expansion", _to_bool),
            "RAG_CACHE_TTL": ("cache_ttl", float),
            "RAG_CACHE_MAXSIZE": ("cache_maxsize", int),
            "RAG_SEMANTIC_CACHE": ("semantic_cache", _to_bool),
            "RAG_SEMANTIC_CACHE_THRESHOLD": ("semantic_cache_threshold", float),
            "RAG_GUARDRAILS": ("guardrails", str),
            "RAG_INJECTION_THRESHOLD": ("injection_threshold", float),
            "RAG_EMBEDDING_BACKEND": ("embedding_backend", str),
            "RAG_EMBEDDING_MODEL": ("embedding_model", str),
            "RAG_PROVIDER": ("provider", str),
            "RAG_TEMPERATURE": ("temperature", float),
            "RAG_OLLAMA_BASE_URL": ("ollama_base_url", str),
            "RAG_OLLAMA_MODEL": ("ollama_model", str),
            "RAG_OPENAI_BASE_URL": ("openai_base_url", str),
            "RAG_OPENAI_MODEL": ("openai_model", str),
            "RAG_REQUEST_TIMEOUT": ("request_timeout", int),
        }
        for env_name, (attr, caster) in env_map.items():
            raw = os.environ.get(env_name)
            if not raw:
                continue
            try:
                setattr(cfg, attr, caster(raw))
            except ValueError as exc:
                raise ValueError(f"{env_name}={raw!r} is invalid: {exc}") from None
        cfg.openai_api_key = os.environ.get("OPENAI_API_KEY", "")
        cfg.openai_base_url = os.environ.get("OPENAI_BASE_URL", cfg.openai_base_url)
        cfg.openai_model = os.environ.get("OPENAI_MODEL", cfg.openai_model)
        return cfg.validate()

    def validate(self) -> "RAGConfig":
        """Normalise the string knobs and reject impossible values.

        Fails fast with a message naming the setting instead of letting a
        typo hang the chunker (``chunk_size=0``), drop text (negative
        overlap), crash at query time or silently weaken a security policy.
        Returns ``self`` so calls can be chained.
        """
        for name, choices in CHOICES.items():
            raw = getattr(self, name)
            value = str(raw).strip().lower()
            if value not in choices:
                raise ValueError(f"{name} must be one of {list(choices)}, got {raw!r}")
            setattr(self, name, value)

        rules: list[tuple[bool, str]] = [
            (self.chunk_size >= 1, "chunk_size must be >= 1"),
            (self.chunk_overlap >= 0, "chunk_overlap must be >= 0"),
            (self.chunk_size >= 2 * self.chunk_overlap,
             "chunk_size must be at least 2x chunk_overlap"),
            (self.top_k >= 1, "top_k must be >= 1"),
            (self.candidate_multiplier >= 1, "candidate_multiplier must be >= 1"),
            (0.0 <= self.mmr_lambda <= 1.0, "mmr_lambda must be within [0, 1]"),
            (self.rrf_k > 0, "rrf_k must be > 0"),
            (self.bm25_k1 >= 0.0, "bm25_k1 must be >= 0"),
            (0.0 <= self.bm25_b <= 1.0, "bm25_b must be within [0, 1]"),
            (self.embedding_dimension >= 1, "embedding_dimension must be >= 1"),
            (self.temperature >= 0.0, "temperature must be >= 0"),
            (self.cache_ttl >= 0.0, "cache_ttl must be >= 0"),
            (self.cache_maxsize >= 1, "cache_maxsize must be >= 1"),
            (0.0 <= self.semantic_cache_threshold <= 1.0,
             "semantic_cache_threshold must be within [0, 1]"),
            # 0 would flag (or block) every question: score >= 0 always holds
            (0.0 < self.injection_threshold <= 1.0, "injection_threshold must be within (0, 1]"),
            (self.snippet_chars >= 1, "snippet_chars must be >= 1"),
            (self.request_timeout >= 1, "request_timeout must be >= 1 second"),
        ]
        for ok, message in rules:
            if not ok:
                raise ValueError(message)
        return self

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)

    def summary(self) -> str:
        lines = [f"{f.name} = {getattr(self, f.name)!r}" for f in fields(self)]
        return "\n".join(lines)
