# Engineering audit — December 2026 (v2.14.0)

A full-repository audit of v2.13.0: every finding below was **reproduced
before it was fixed**, every fix landed with regression tests (verified to
fail on the previous code where practical), and every performance claim is
a before/after measurement. The work shipped in
[v2.14.0](https://github.com/Abolfazlrwm/Machine-Learning/releases/tag/v2.14.0).

## Security

| # | Finding | Severity | Evidence before the fix | Fix |
|---|---|---|---|---|
| S1 | **ReDoS in the prompt-injection guardrails.** Persian rules chained up to four unbounded `[\s\u200c]*` gaps around optional groups; guardrails screen every question by default. | Critical (unauthenticated CPU exhaustion) | `"پرامپت" + " " * 200` took 5.0 s; growth O(n⁴) → a single 2,000-char API question ≈ 13.7 h of CPU | screening runs on a normalised form (NFKC, Arabic→Persian letters, invisible characters stripped, whitespace/ZWNJ runs collapsed) and every gap is bounded `{0,3}`: 0.55 ms for the same input; verdicts on the 100 golden questions unchanged; zero-width/fullwidth/tatweel/bidi evasions now detected |
| S2 | **Path traversal into pickle deserialisation** in `GET /v1/stock/signal`: the ticker became part of globbed file names and of the path given to `joblib.load`. | High (RCE primitive; needs a writable location reachable by `../`) | `ticker=../EVIL` loaded `stock-movement-ml/EVIL_Random_Forest.joblib`; a benign pickle payload executed (marker file written) | strict symbol grammar at the API (422) and in the service, glob escaping, resolved paths must stay inside `data/`/`models/`, report-supplied model names validated |
| S3 | **Prometheus label-cardinality DoS**: unmatched URLs and arbitrary HTTP verbs became label values. | High (unbounded memory) | 200 random URLs → 201 series, `/v1/metrics` 330 KB | unmatched routes → `<unmatched>`, unknown verbs → `OTHER` |
| S4 | **`RAG_GUARDRAILS=BLOCK` silently ran the weaker `flag` policy** (case-sensitive comparison) — injection attempts were answered. | High (security control silently disabled) | reproduced via env var | `RAGConfig.validate()` normalises and checks every knob; invalid values fail fast |
| S5 | Upstream exception text (internal hostnames, URLs) returned to API clients. | Medium | `generation failed: HTTPConnectionPool(host='…')` | clients get the exception class + hint; details are logged |
| S6 | Client `X-Request-ID` echoed unvalidated; decoded request path written raw to logs (`%0A` forges log lines). | Low | — | token grammar for request ids; control characters escaped in logs |
| S7 | Unbounded request bodies were buffered before validation. | Medium (memory) | — | `SERVING_MAX_BODY_BYTES` (default 1 MiB) → 413, also for chunked bodies |
| S8 | CI tokens had default (write) permissions; the Vercel CLI ran unpinned (`@latest`) with the deploy token. | Medium (supply chain) | — | `contents: read` by default, write only for the release job; CLI major pinned |

No secrets were found in the 36 MB git history (scanned for OpenAI, HF,
GitHub, AWS, Slack and private-key patterns); `pip-audit` reports no known
vulnerabilities in any of the nine requirement sets.

## Correctness and data integrity

| Finding | Impact | Fix |
|---|---|---|
| **The serving images were unbuildable** since they were introduced (v2.2.0): `requirements-docker.txt` includes `requirements.txt`, which the Dockerfiles never copied | `docker compose up --build` always failed | both files copied; a packaging test parses every `COPY`; a new Docker workflow builds and smoke-tests the container |
| Root-owned NLTK archives (mode 0600) unreadable by the non-root container user | SMS would answer 503 in the container | corpora extracted at build time; smoke test checks them as the runtime user |
| **SMS train/serve skew**: the API's copy of the cleaner silently skipped stop-words and lemmatisation without NLTK (always the case in Docker) | holdout accuracy 0.9749 → 0.9686, spam recall 0.840 → 0.793 | serving runs the training preprocessing; missing runtime/corpora → 503, never silent skew |
| Committed SMS model pickled with scikit-learn 1.5.2, installed with ≥ 1.9.1 | `InconsistentVersionWarning` on every load | retrained with 1.9.1 (identical published metrics, 99.98% label agreement) + provenance sidecar; image pins the minor series |
| **Stale/torn RAG indexes reused**: no record of the embedder, chunking or corpus | crash at query time (dimension mismatch) or silent wrong retrieval | index manifest + corpus fingerprint → automatic rebuild; atomic writes; integrity checks |
| Streamlit UI / `.env.example` defaulted to e5-base (768-d) while the pipeline and artifacts use e5-small (384-d) — sharing one compose volume | the two services broke each other's index | defaults come from `RAGConfig.from_env()`; contract tests |
| CLI ignored the documented `RAG_*` variables; `build` required an LLM | API and CLI disagreed; `build` failed without an OpenAI key | env first, flags on top; LLM only for `ask`/`chat` |
| `chunk_size=0` looped forever; negative overlap dropped text; chunks overshot the size bound | hang / data loss | validated; size bound holds (property-tested); default output byte-identical |
| Documents sharing a stem (`guide.md` + `guide.pdf`) got identical chunk ids | different chunks merged in RRF fusion | colliding stems keep their extension |
| Error envelope only on some errors (404/405/422/500 used other shapes) | clients could not rely on the documented contract | one envelope for every error |
| `stream=true` on an unavailable backend answered **200** with an SSE `error`; failed builds grew `sys.path` per request | wrong status for clients and monitors; memory growth | readiness settled before streaming → 503; path inserted once |
| Lean runtime: health said `sms=available`, classify returned 500 | broken degrade contract | dependency probes + 503 |
| OpenAI-compatible streams crashed on chunks without `choices` (Azure preamble, usage chunk); Ollama error records ignored; streams never closed | crashes, truncated answers cached, leaked connections | tolerant parsing, `ProviderError`, context-managed streams |
| TinyGPT `sample()` crashed for `top_k` > vocabulary and empty prompts | CLI crashes | clamped / clear errors; Space copy kept byte-identical by a test |
| `docs/deployment.md` documented `scripts/make_static_embeddings.py`, which never existed | unusable instructions | script implemented; reproduces the committed bundle (min cosine 1.0) |

## Performance (measured before → after)

| Path | Before | After | Method |
|---|---|---|---|
| `GET /v1/stock/signal` (real AAPL artifacts) | 237.9 ms | 24.1 ms | median of 30 calls; models/features cached by mtime |
| Dense RAG query with real E5-small (CPU) | 1,115 ms | 27.3 ms | median of 40 queries; MMR reuses stored vectors |
| BM25 query, 20k chunks | 118.6 ms | 2.55 ms | inverted index; scores equal the textbook formula at 1e-12 |
| UserBasedCF `recommend()` (MovieLens-small shape) | 2.86 s | 0.22 s | CSC column access; predictions bit-identical |
| `evaluate.py --compare` | 3 index builds | 1 | shared index |
| LLM provider connections | 1 per call | reused | per-thread `requests.Session`; 5 calls → 1 TCP connection |

Retrieval quality is unchanged by every optimisation: golden-set metrics
(fake backend, all four modes) match the committed CI report exactly, and
the real-E5 metrics are identical before and after (same index, both code
versions).

## Verification

* 559 automated tests across the seven projects (was 326), including
  property tests, reference-implementation equivalence tests and an
  end-to-end run against a real uvicorn server.
* Static gates: ruff over the whole tree, mypy on the serving layer *and*
  the RAG package, bandit (medium+) on every shipped package, CodeQL.
* CI now builds the Docker image and smoke-tests the running container.

## Known limitations

* The MovieLens evaluation test could not run on the audit machine (TLS to
  grouplens.org is intercepted on that network); recommender performance
  was measured on a synthetic dataset with MovieLens-small's shape.
* The stock pipeline re-run reproduced the published walk-forward ROC-AUC
  (0.534 vs 0.53) but a lower out-of-sample return (+23.7% vs +25.45%),
  most likely from revised upstream prices; the README keeps the original
  run and this note.
* The HF Docker Space package was fixed and is covered by packaging tests,
  but not deployed (Hugging Face requires PRO for Docker Spaces).
