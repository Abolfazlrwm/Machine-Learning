# Model Card — Persian RAG Assistant

Structured after the model-card convention (Mitchell et al., 2019): what the
system is for, what it was measured on, and where it should not be trusted.
Every number below is reproduced by the in-repo evaluation pipeline — nothing
here is hand-typed from memory.

| Field | Value |
|---|---|
| System type | Extractive retrieval-augmented QA — retrieves, then answers **with numbered citations**; explicitly *not* a free-form generator |
| Languages | Persian (queries + corpus); English used for bilingual query expansion |
| Retrieval | Multilingual E5 dense embeddings (FAISS) fused with a **from-scratch BM25** via RRF; switchable dense / sparse / hybrid modes; optional re-rank stage (offline lexical / neural cross-encoder) |
| Corpus | Small in-repo Persian corpus — **6 documents** (`.txt` / `.md` / `.pdf` loaders) |
| Safety | Bilingual **prompt-injection guardrails**, exact + paraphrase-aware answer cache, explicit refusal fallback |
| Serving | FastAPI under `/v1` with API-key auth, CORS deny-by-default, Prometheus metrics, per-stage traces |
| License | MIT |
| Status | Production-shaped demo — live on Hugging Face Spaces, embedded in the landing page |

## Intended use

Ask questions **in Persian** that the six-document corpus can actually answer.
The system is built for grounded, auditable answers: each response cites the
source passages it drew from, and when the corpus does not contain the answer
it says so ("I can't answer from these documents") instead of improvising.

## Out-of-scope

- General-purpose chat or open-domain world knowledge beyond the corpus.
- Medical, legal or financial advice.
- Any deployment where a hallucinated citation would be costly — the guardrails
  reduce that risk, but the eval scale (below) is demo-scale, not audited
  production scale.

## Evaluation

| Measurement | Result |
|---|---|
| Functional gate: **100 golden Persian questions** over the 6-document corpus | re-rank lifts hybrid **Hit@1 0.81 → 0.92** (11 targeted fixes, 0 regressions) |
| Real-embedding re-measurement (multilingual E5, all 100 pairs, 2026-12-07) | hybrid **Hit@1 0.96**, **MRR 0.98** — [report](evaluation/results/eval_report_e5_2026-12.md) |
| Historical real-embedding headline (pre-v2.7.0 30-pair set, 2026-11-05 toolchain) | hybrid Hit@1 0.9667, MRR 0.9833 (the same 30 questions score 0.9333 / 0.9667 on the 2026-12 toolchain) |
| Test suite | **188 unit/integration tests** — green locally and in CI (py3.11–3.13) |

Sources of truth: `evaluation/results/eval_report.md`, `docs/rag/evaluation.md`
(RAGAS-style methodology and the `ndcg@k` rationale), `docs/rag/error-analysis.md`.

## Limitations & bias

- **Corpus-bounded**: quality is capped by the 6 documents; retrieval cannot
  conjure facts the corpus never had.
- **Small eval sets** (30 / 100 pairs): the numbers are honest and reproducible,
  but directional — do not read them as production SLAs.
- **Inherited model bias**: multilingual E5 brings its own multilingual biases;
  Persian morphology and ezafe handling are imperfect in dense retrieval.
- **Extractive by design**: no synthesis across distant passages; multi-hop
  questions may need more than one query.
- The re-rank default is the offline lexical re-ranker; the neural
  cross-encoder is opt-in (heavier, better).

## Reproduce

```bash
cd rag-farsi-assistant
python -m pytest tests/ -q          # 188 passed
# evaluation pipeline + methodology: docs/rag/evaluation.md
```

## Contact

Vulnerabilities: [private security advisories](https://github.com/Abolfazlrwm/Machine-Learning/security/advisories/new)
(see [SECURITY.md](../SECURITY.md)). Everything else: GitHub issues.
