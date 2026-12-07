# Retrieval

The retrieval layer is the heart of the assistant: three modes share one
index and are compared on the same golden set.

## Modes

| mode | path | notes |
|---|---|---|
| `dense` | embed question → FAISS cosine → MMR | `mmr_lambda=0.7` balances relevance vs diversity |
| `sparse` | BM25 over tokenised chunks | `k1=1.5`, `b=0.75` |
| `hybrid` | BM25 + dense fused by Reciprocal Rank Fusion | `rrf_k=60`; the default |

### Re-rank stage

Both `sparse` and `hybrid` can pass their top candidates through a
re-ranker (`RAGConfig.reranker` / `RAG_RERANKER`):

| backend | what it is | when to use |
|---|---|---|
| `lexical` | rarity-weighted query-term coverage, `w(t) = log(1 + N/df(t))` over the candidate batch — deterministic, dependency-free | CI, offline, smoke deployments |
| `cross-encoder` | `sentence_transformers.CrossEncoder`, e.g. `BAAI/bge-reranker-v2-m3` | production, when the model can be downloaded |
| `noop` | keeps order | tests |

A cross-encoder reads (query, candidate) *jointly* and is more precise
than bi-encoder similarity, but cannot be pre-computed — hence the
two-stage shape: recall with the cheap retriever, precision with the
re-ranker. The lexical stand-in scores the same interface, so swapping is
a config change, not a code change.

### Query understanding

`src/query.py` folds Persian orthography variants, detects mixed-script
questions and appends cross-language expansion terms to the **lexical**
sub-query only — the dense sub-query embeds the visitor's original
wording, so expansions never pull the embedding off-topic.

Set `RAG_QUERY_EXPANSION=0` to compare against the unexpanded question.
Script profiling and the original input to the dense embedder are unchanged.

### Cached answers and updated documents

`RAG_CACHE_TTL` sets an answer's lifetime in seconds (`0` disables caching).
With `RAG_SEMANTIC_CACHE=1`, a paraphrase can reuse an answer, but a hit does
not renew its lifetime. A successful index rebuild or reload starts an empty
answer cache. A stream already underway can finish against its original
sources without making those sources available to queries against the new
index. Cached streams preserve line breaks and indentation.

## Measured quality (CI baseline)

The [CI-reproducible baseline](https://github.com/Abolfazlrwm/Machine-Learning/blob/main/rag-farsi-assistant/evaluation/results/eval_report_ci.md)
uses the hashing embedder so it runs anywhere. On its 100 questions,
lexical re-ranking raises hybrid Hit@1 from **0.81 to 0.92**. See the
linked report for the full table, or the [dated real-E5 evaluation](https://github.com/Abolfazlrwm/Machine-Learning/blob/main/rag-farsi-assistant/evaluation/results/eval_report_e5_2026-12.md)
for results with model embeddings.

Reproduce it:

```bash
cd rag-farsi-assistant
python evaluate.py --backend fake --compare --generation
```
