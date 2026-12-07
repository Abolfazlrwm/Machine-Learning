# Persian RAG Assistant 📚

A retrieval-augmented generation (RAG) assistant that answers questions
**in Persian**, strictly grounded in a small document corpus — with source
citations and an explicit "I can't answer from these documents" fallback.

Designed as a clean, dependency-light reference implementation:

- **hybrid retrieval**: **multilingual E5 embeddings** + **FAISS** fused with a
  **from-scratch BM25** via **Reciprocal Rank Fusion**, plus optional
  **cross-encoder re-ranking** and **MMR** diversity,
- **three switchable modes**: `dense` / `sparse` / `hybrid` — one CLI flag or
  env var, evaluated side-by-side in `evaluation/results/`,
- **provider abstraction**: run the LLM locally with **Ollama** (free, no key)
  or switch to **any OpenAI-compatible API** (OpenAI / OpenRouter / Groq) with
  one environment variable,
- **RAGAS-style evaluation suite**: context precision/recall, faithfulness and
  answer relevancy over the current 100-pair golden set — deterministic, no judge LLM needed,
- **Streamlit chat UI** with source panels, plus a CLI and an evaluation script,
- a **"fake" hashing embedder** so the whole pipeline runs without model
  downloads — used by the test suite and CI.

> 🔎 **Live demo:** [farsi-rag-assistant on Hugging Face Spaces](https://huggingface.co/spaces/Abol0pati/farsi-rag-assistant)
> — a browser-only edition of the hybrid retriever (E5 + BM25 + RRF, zero
> server-side inference). Source: [`../hf-space-static/`](../hf-space-static/)

## Architecture

```
                          ┌────────────────────────────┐
question ──► query plan ──►│ fold · script mix · expand │
                          └─────────────┬──────────────┘
                     original │        │ expanded (lexical only)
                              ▼        ▼
data/*.txt + *.pdf ──► chunker ──► embedder ──► FAISS store ──┐
                                                      ├─► RRF fusion ─► top-k
lexical query ──► BM25 (from scratch) ────────────────┘        │
                                                               ▼
                                               numbered context prompt
                                                               │
                                        LLM provider (Ollama / OpenAI-compatible)
                                                               │
                                                               ▼
                                     grounded Persian answer + sources [1][2]
                                               + meta: stage timings · cache
```

| Module | Responsibility |
|---|---|
| `src/config.py` | single `RAGConfig` dataclass, `RAG_*` env overrides |
| `src/data_loader.py` | loads `.txt` / `.md` / `.pdf` corpus into `Document` objects |
| `src/chunker.py` | paragraph→sentence-aware splitting with overlap (Persian sentence enders `؟ ! .` supported) |
| `src/embedder.py` | `SentenceTransformerEmbedder` (auto E5 prefixes) + `FakeHashEmbedder` fallback |
| `src/vector_store.py` | FAISS `IndexFlatIP` (cosine on normalised vectors) with pure-NumPy fallback, save/load |
| `src/retriever.py` | top-k retrieval + Maximal Marginal Relevance for diversity |
| `src/bm25.py` | **BM25 (Okapi) from scratch** — Persian normalisation (Arabic Yeh/Keh, ZWNJ, stopwords), zero dependencies |
| `src/query.py` | **bilingual query understanding** — fold to BM25-canonical form, script-mix profile, cross-language synonym expansion (lexical side only) |
| `src/hybrid.py` | **Reciprocal Rank Fusion** + `HybridRetriever` with `dense` / `sparse` / `hybrid` modes, per-stage trace spans |
| `src/rerank.py` | **re-ranker hook** — offline `LexicalReranker` or neural `CrossEncoderReranker` (e.g. `BAAI/bge-reranker-v2-m3`) |
| `src/guardrails.py` | **prompt-injection screening** (OWASP LLM01): bilingual fa/en rules, `off`/`flag`/`block` policies |
| `src/llm/` | `LLMProvider` interface, `OllamaProvider`, `OpenAIProvider`, factory |
| `src/prompts.py` | strict Persian system prompt: answer only from context, cite `[n]`, admit gaps |
| `src/cache.py` | thread-safe **TTL + LRU answer cache** with hit/miss/expiry/eviction stats |
| `src/observability.py` | per-request **stage traces** + **Prometheus text format** metrics registry (stdlib only) |
| `src/pipeline.py` | `RAGPipeline` facade: build/load index, retrieve (with query plan), generate, cache, meta |
| `evaluation/metrics.py` | **RAGAS-style suite**: context precision/recall, faithfulness, answer relevancy |
| `app.py` / `main.py` / `evaluate.py` | Streamlit chat / CLI / retrieval + generation metrics |

## Quick start

```bash
pip install -r requirements.txt

# 1) build the vector index from data/ (RAG_* env vars apply; flags override)
python main.py build
python main.py build --if-stale   # no-op when the stored index is current

# 2) ask a question (CLI)
python main.py ask "بیش‌برازش چیست و چطور با آن مقابله می‌شود؟"

#    pick the retrieval mode explicitly (default = hybrid)
python main.py ask "پس‌انتشار خطا چگونه کار می‌کند؟" --mode sparse

# 3) or chat in the browser
streamlit run app.py
```

### Choosing the LLM

| Provider | Setup | Cost |
|---|---|---|
| Ollama (default) | install [Ollama](https://ollama.com), then `ollama pull llama3.1 && ollama serve` | free, local |
| OpenAI-compatible | `export OPENAI_API_KEY=...` (optionally `OPENAI_BASE_URL`, `OPENAI_MODEL`) | API pricing |

Switch with `python main.py ask ... --provider openai` or the sidebar radio in
the Streamlit app. Any OpenAI-compatible endpoint works — e.g. OpenRouter:

```bash
export OPENAI_BASE_URL=https://openrouter.ai/api/v1
export OPENAI_MODEL=meta-llama/llama-3.1-8b-instruct
```

### Embedding backends

| Backend | Model | Use case |
|---|---|---|
| `sentence-transformers` | `intfloat/multilingual-e5-base` (default) | real semantic retrieval, strong Persian quality |
| `sentence-transformers` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | lighter / faster download |
| `fake` | hashed bag-of-words (no downloads) | tests, CI, plumbing demos |

## 🔎 Hybrid retrieval (BM25 + RRF)

Dense embeddings understand *meaning*; BM25 understands *exact vocabulary* —
and Farsi technical text is full of terms where exact lexical match matters
(«پس‌انتشار», «فیلترینگ مشارکتی», RAG, BERT). The hybrid retriever fetches
candidates from both systems and fuses their **rankings** (score scales are
incomparable) with Reciprocal Rank Fusion:

    RRF(d) = Σ_rankers 1 / (rrf_k + rank_ranker(d))

The BM25 index is implemented from scratch in `src/bm25.py` (no rank-bm25
dependency) with Persian-aware tokenisation: Arabic Yeh/Keh → Persian forms,
zero-width non-joiner removal, punctuation stripping and a built-in stopword
list. An optional cross-encoder re-ranker (`src/rerank.py`) can refine the
fused list when `sentence-transformers` is installed.

## ⚡ Answer caching (exact + semantic)

Repeated traffic is the norm, not the exception. With `RAG_CACHE_TTL` > 0 the
pipeline memoises final answers behind two interchangeable caches:

| Cache | Identity | Catches | Env |
|---|---|---|---|
| exact (`src/cache.py`) | SHA1 of folded question + settings | byte-identical repeats | `RAG_CACHE_TTL=600` |
| semantic (`src/semantic_cache.py`) | cosine similarity of question embeddings | repeats **and paraphrases** | `RAG_SEMANTIC_CACHE=1`, `RAG_SEMANTIC_CACHE_THRESHOLD=0.92` |

The semantic cache embeds each incoming question once — the same embedder the
retriever already uses — and serves the best match above the threshold: one
query embedding replaces the entire retrieval + generation path. Namespaces
fold the retrieval settings into the cache identity (a `top_k`/mode/reranker
change never cross-contaminates), byte-equal vectors short-circuit to
similarity 1.0 so an exact repeat can never miss, and hits carry
`meta.cache_similarity` for threshold tuning. Both caches are thread-safe
TTL + LRU with injectable clocks and expose hit/miss/expiry/eviction stats
through `pipeline.stats()`. Both are off by default — the evaluation suite
stays deterministic.

## ⚡ Real-time streaming (v2.6.0)

`RAGPipeline.answer_stream()` is the streaming twin of `answer()`: same
guardrail policy, same cache identity, same retrieval — but the LLM reply
is forwarded as it is generated instead of buffered. `LLMProvider.stream()`
yields deltas on every backend (OpenAI-compatible endpoints parse the SSE
protocol, Ollama parses its NDJSON stream; anything else buffers
`generate()` into one delta), and the fragments concatenate byte-for-byte
to the buffered answer — so the answer cache stores exactly the same
string either way.

Events arrive as `sources → token* → done`:

- `sources` — citations first, so a UI renders grounding before the first
  token arrives;
- `token` — answer fragments (real LLM deltas; cached, extractive and
  refused answers are re-chunked into small word groups);
- `done` — cache outcome, stage timings, query plan and, when flagged, the
  prompt-injection report.

```python
for event in pipeline.answer_stream("بیش‌برازش چیست؟"):
    if event["type"] == "token":
        print(event["text"], end="", flush=True)
```

## 📊 Evaluation

### Retrieval — dense vs sparse vs hybrid

100 golden Persian questions over the 6-document corpus
(`evaluation/qa_pairs.json`, 15–19 per document), measuring whether the correct
source document appears in the top-k (`Hit@k`) and the mean reciprocal rank
(`MRR`). The real-embedding headline numbers below were measured with
**`intfloat/multilingual-e5-base`** on the pre-v2.7.0 30-pair set:

```bash
python evaluate.py --compare --generation --rebuild \
    --out evaluation/results/eval_report
```

| Retrieval mode | Hit@1 | Hit@2 | Hit@3 | MRR |
|---|---|---|---|---|
| dense (E5 + MMR) | 0.933 | **1.000** | **1.000** | 0.967 |
| sparse (BM25 from scratch) | 0.933 | 0.967 | **1.000** | 0.961 |
| hybrid (E5 + BM25 via RRF) | **0.967** | **1.000** | **1.000** | **0.983** |

Dense and sparse each miss a different question — exactly the failure mode
Reciprocal Rank Fusion exists for. Fusing the two rankings recovers both
(Hit@1 0.933 → **0.967**, MRR 0.967 → **0.983**), so `hybrid` is the default
retrieval mode.

> Re-measured on 2026-12-07 with the current toolchain (sentence-transformers 6.3,
> transformers 5.26, torch 2.15 CPU): hybrid stays the best mode — Hit@1 **0.96**,
> MRR **0.98** over all 100 pairs (0.9333 / 0.9667 on the original 30). See
> [`eval_report_e5_2026-12.md`](evaluation/results/eval_report_e5_2026-12.md).

The same harness also reports **nDCG@k** and a `hybrid+rerank` column: the
hybrid candidates passed through the offline `LexicalReranker`. On the
current **100-pair CI-reproducible baseline**
(`evaluation/results/eval_report_ci.json`, fake hash embedder — deterministic,
no downloads) the picture is:

| Retrieval mode (fake backend, n=100) | Hit@1 | Hit@3 | MRR |
|---|---|---|---|
| dense | 0.63 | 0.86 | 0.735 |
| sparse (BM25) | 0.92 | 1.00 | 0.958 |
| hybrid (RRF) | 0.81 | 0.99 | 0.888 |
| hybrid + rerank | **0.92** | 0.99 | 0.952 |

At this scale the re-rank stage is a **pure win: 11 fixes, 0 regressions**
(hybrid hit@1 0.81 → 0.92). Where the remaining errors come from — RRF
dilution, cross-document topic overlap, lexical gaps — is analysed
question-by-question in the [error analysis](../docs/rag/error-analysis.md)
page and its pre-executed notebook. The neural cross-encoder plugs into the
same call site when the model can be downloaded.

### Generation — RAGAS-style suite (`evaluation/metrics.py`)

Deterministic, judge-free proxies of the four RAGAS dimensions, computed over
the golden set. On the pre-v2.7.0 30-pair set with the extractive fallback
scored by the real E5 embedder:

| Metric | Value |
|---|---|
| doc hit rate | 1.000 |
| context precision (AP-style) | 0.942 |
| context recall | 0.979 |
| faithfulness | 1.000 |
| answer relevancy (E5 cosine) | 0.846 |

On the 100-pair CI baseline (fake-backend cosine, extractive answers):
doc hit rate 1.000 · context precision 0.768 · context recall 0.934 ·
faithfulness 1.000 · answer relevancy 0.355 — per-question rows live in
`evaluation/results/eval_rows.json`.

### Safety — prompt-injection guardrails (`src/guardrails.py`)

Every question is screened against a deterministic bilingual rule set
(instruction override, prompt exfiltration, filter bypass, jailbreak
lexicon, credential fishing — fa *and* en). `RAG_GUARDRAILS` picks the
policy: `flag` (default — answer anyway, attach `meta["injection"]` with
score + matched rules) or `block` (refuse before retrieval and the LLM).
Weak lexicon matches need corroboration, so ordinary questions that merely
contain «نادیده» stay below the threshold — pinned by tests.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -q     # 295 tests, no network / no model downloads
```

**Index integrity.** The persisted index carries a manifest (embedding
model, dimension, chunk settings and a SHA-256 of the corpus). Loading an
index whose manifest no longer matches — another embedding model, an
edited document, new chunk settings, a torn write — triggers an automatic
rebuild instead of silently retrieving with stale vectors; `python main.py
info` explains why an index is stale. All `RAG_*` settings are validated
at startup (e.g. `RAG_GUARDRAILS=BLOCK` is normalised to `block`; an
unknown retrieval mode or `RAG_CHUNK_SIZE=0` fails with a message naming
the setting).

Covers: chunk size & overlap guarantees, determinism and normalisation of
embeddings, FAISS/numpy store round-trips, MMR de-duplication, prompt
construction (context numbering, strict system prompt), index save/load
equivalence, the provider factory, BM25 ranking + Persian normalisation,
RRF fusion with hand-computed scores, hybrid mode switching, the reranker
plumbing, the exact and semantic answer caches and the RAGAS-style metrics
on hand-computed fixtures.
