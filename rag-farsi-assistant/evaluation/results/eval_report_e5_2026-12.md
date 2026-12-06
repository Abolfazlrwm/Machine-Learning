# Real-E5 retrieval re-measurement (2026-12-07)

Model `intfloat/multilingual-e5-small` · sentence-transformers 6.3.0 ·
transformers 5.26.0 · torch 2.15.0+cpu · faiss-cpu 1.16.1 · chunking 700/150 ·
query expansion on · no re-ranker · Hit@k over the top 3.

| mode | original 30: hit@1 | original 30: MRR | all 100: hit@1 | all 100: hit@3 | all 100: MRR |
|---|---|---|---|---|---|
| dense | 0.8333 | 0.9056 | 0.91 | 1.0 | 0.95 |
| sparse | 0.9 | 0.9444 | 0.92 | 1.0 | 0.9583 |
| hybrid | 0.9333 | 0.9667 | 0.96 | 1.0 | 0.98 |

* The numbers are **identical before and after** the 2026-12 engineering
  audit (same index evaluated with both code versions).
* The historical 30-pair report (`eval_report.json`, 2026-11-05, older
  toolchain) recorded hybrid Hit@1 0.9667 / MRR 0.9833; on the same 30
  questions today the hybrid ranking scores 0.9333 / 0.9667 — one question
  moves from rank 1 to rank 2. Both reports are kept; this one is current.
* Dense-mode query latency on CPU (median of 40 queries): **1115.2 ms →
  27.3 ms** after MMR stopped re-embedding the candidate passages.

Reproduce: build the index with the real backend and run
`python evaluate.py --compare --backend sentence-transformers --no-rerank`.
