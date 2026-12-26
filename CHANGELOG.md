# Changelog

All notable changes to this portfolio are documented here.
The format loosely follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and versioning follows SemVer on the repository-level tags (`v*`).

## [Unreleased]

### Fixed — Persian RAG retrieval and answer caching
- Semantic cache hits no longer extend an answer's lifetime, and expired
  answers no longer displace live ones when the cache fills up.
- Rebuilding or reloading the index retires its answer cache, even when the
  number of chunks stays the same. An earlier stream can finish without
  putting obsolete citations into the new cache.
- Cached SSE responses retain paragraph breaks, indentation and other whitespace.
- `RAG_QUERY_EXPANSION=0` now disables glossary expansion in standalone,
  buffered and streamed retrieval. A search miss in an existing index no
  longer tells the user to rebuild it.

### Changed — scikit-learn 1.10
- The SMS model is retrained with scikit-learn 1.10, and the serving image and
  CI move to that series. All 5,572 bundled messages get the same label and
  probability as before.

## [2.14.0] — 2026-12-07

An engineering audit of the whole repository: every finding was reproduced
before it was fixed, every fix ships with regression tests, and every
performance number is a before/after measurement. Full write-up:
[`docs/engineering-audit.md`](docs/engineering-audit.md).

### Security
- **Guardrail ReDoS (critical).** Persian prompt-injection rules chained
  unbounded `[\s\u200c]*` gaps around optional groups: one keyword plus
  whitespace forced O(n⁴) backtracking (5 s at 200 spaces; a 2,000-char API
  question ≈ 13.7 h of CPU, unauthenticated, guardrails on by default).
  Screening now runs on a normalised form (NFKC, Arabic→Persian letters,
  invisible characters stripped, whitespace/ZWNJ runs collapsed) and all
  gaps are bounded — the same input takes 0.55 ms, golden-set verdicts are
  unchanged, and zero-width/fullwidth/tatweel/bidi evasions are detected.
- **Ticker path traversal → pickle deserialisation.** `ticker=../EVIL` in
  `/v1/stock/signal` escaped `data/` and `models/`; a reproduction executed
  a pickle payload placed outside them. Strict symbol grammar (422) at the
  API and in the service, glob escaping, path containment checks.
- **Metric label cardinality.** Unmatched URLs and arbitrary HTTP verbs
  minted new Prometheus series (unbounded memory); they now map to
  `<unmatched>` / `OTHER`.
- **`RAG_GUARDRAILS=BLOCK` silently ran the `flag` policy** (case-sensitive
  comparison), answering injection attempts. All `RAG_*` settings are now
  normalised and validated at startup with messages naming the setting.
- Upstream provider errors no longer leak internal hostnames/URLs to API
  clients (logged server-side instead); `X-Request-ID` values are validated;
  control characters in logged paths are escaped.
- CI: workflow tokens default to read-only (write only for the release
  job); the Vercel CLI major is pinned (was `@latest` with the deploy token).

### Fixed
- **The serving Docker images were unbuildable since v2.2.0**:
  `requirements-docker.txt` includes `requirements.txt`, which the
  Dockerfiles never copied (the HF Space staging set shipped neither file).
  Fixed, guarded by a packaging test, and the new Docker workflow builds the
  image and smoke-tests the running container. NLTK corpora are extracted
  at build time so the non-root runtime user can read them.
- **SMS train/serve skew**: the API kept its own copy of the text cleaner
  that silently skipped stop-word removal and lemmatisation without NLTK —
  always the case in the image (accuracy 0.9749 → 0.9686, spam recall
  0.840 → 0.793). The API now runs the training preprocessing and answers
  503 when its runtime is missing; in a lean runtime health no longer
  claims `sms=available` while classify returns 500.
- The committed SMS model (pickled by scikit-learn 1.5.2, loaded by ≥ 1.9.1)
  was retrained with the pinned toolchain — identical published metrics,
  99.98% label agreement — and ships a provenance sidecar
  (`spam_classifier.meta.json`); the image pins scikit-learn's minor series.
- **Stale or torn RAG indexes**: the index now records a manifest
  (embedder, dimension, chunking, corpus SHA-256) and is rebuilt
  automatically when it no longer matches (it crashed at query time or
  silently retrieved with the wrong model's vectors); writes are atomic and
  loads cross-check files.
- The Streamlit UI and `.env.example` defaulted to e5-base (768-d) while
  everything else uses e5-small (384-d) — in docker-compose the services
  broke each other's shared index.
- The CLI ignored the documented `RAG_*` variables and required an LLM for
  `build`/`info`.
- One error envelope for **every** error (404/405/422/500 used other
  shapes); 422 lists field errors without echoing the input.
- `stream=true` on an unavailable backend returned HTTP 200; failed builds
  grew `sys.path` on every request.
- Chunker: `chunk_size=0` hung, negative overlap dropped text, chunks
  overshot `chunk_size` (default output unchanged).
- LLM providers: OpenAI-compatible streams crashed on chunks without
  `choices` (Azure preamble, usage chunk); Ollama error records were
  ignored (truncated answers cached); streams were never closed.
- Documents sharing a file stem produced identical chunk ids that merged
  in RRF fusion.
- TinyGPT: `top_k` above the vocabulary and empty prompts crashed; CLIs
  validate their arguments; the Space's vendored copy is guarded by a test.
- `sms-spam` re-contacted the NLTK index on every cold start (wordnet is
  installed as a zip); its suite runs in half the time.
- `scripts/make_static_embeddings.py` was documented but never existed — it
  is now implemented and reproduces the committed browser bundle.

### Performance
- `/v1/stock/signal`: 237.9 → 24.1 ms median (models and features cached by
  file mtime).
- Dense RAG queries with real E5 on CPU: 1,115 → 27.3 ms median — MMR now
  reuses stored vectors instead of re-embedding every candidate.
- BM25 inverted index: 118.6 → 2.55 ms per query at 20k chunks (scores
  match the textbook formula; golden-set metrics identical).
- Recommender `recommend()`: 2.86 → 0.22 s (user CF), 1.46 → 0.22 s (item
  CF), predictions bit-identical.
- `evaluate.py --compare` builds the index once instead of per mode; LLM
  providers reuse keep-alive connections.

### Added
- Serving: request-body cap (`SERVING_MAX_BODY_BYTES`, 413), opt-in
  per-client rate limiting (`SERVING_RATE_LIMIT`, 429 + `Retry-After`),
  defensive response headers, liveness/readiness probes
  (`/v1/health/live`, `/v1/health/ready`, `SERVING_REQUIRED_SERVICES`),
  batch SMS classification (`POST /v1/sms/classify/batch`).
- RAG CLI: `build --if-stale`; `info` explains why an index is stale.
- A dated real-E5 re-measurement with pinned toolchain versions
  (`evaluation/results/eval_report_e5_2026-12.md`): hybrid Hit@1 0.96 /
  MRR 0.98 on all 100 pairs; the historical 30-pair figure (0.9667 /
  0.9833) reproduces as 0.9333 / 0.9667 on today's toolchain.
- Docs: engineering-audit page, error-code table, production checklist.

### Changed
- The API reports its real version (it was stuck at 2.6.0); one version
  string is enforced across the API, CITATION.cff, CHANGELOG and compose.
- The serving images install CPU-only PyTorch.
- CI: ruff on the whole tree, mypy on the RAG package, FAISS in the RAG
  matrix, a full-runtime serving job (fails on skips), bandit on every
  package, a Docker build + container smoke test; releases run every suite.

### Added — governance & supply-chain pass
- **Verifiable release artifacts**: releases now also attach a
  `SHA256SUMS-<tag>.txt` manifest over the published SBOM bytes — download the
  assets and run `sha256sum -c SHA256SUMS-<tag>.txt` to verify them. The
  manifest was retroactively attached to v2.13.0 over the exact published
  bytes.
- **Landing social layer**: Open Graph image (1280×640 social preview),
  `og:url` / `og:type` / `og:site_name` / `og:image:alt`, a canonical link and
  a Twitter `summary_large_image` card — shared links now render a real
  preview card.

### Added — professional completeness pass
- **Model cards** for the two flagship systems (`rag-farsi-assistant/MODEL_CARD.md`,
  `tiny-gpt-from-scratch/MODEL_CARD.md`): intended use, out-of-scope, the honest
  eval numbers with their exact set sizes, documented limitations & bias, and
  reproduce commands.
- **RFC 9116 security.txt**: served by the API at `/.well-known/security.txt`
  (unit-tested) and shipped with the landing page — the private reporting
  channel surfaces where scanners expect it.
- **OpenAPI contact + license metadata** on the FastAPI app — `/docs` now names
  the author and the MIT license.
- **Landing 404 page** (palette-consistent, responsive) and `robots.txt`.

## [2.13.0] — 2026-12-01

### Added — product engineering pass
- **Landing page v2** (`landing/`): the two HF Spaces are now embedded in the
  page behind accessible tabs (ARIA roles, arrow-key navigation, lazy-loaded
  iframes with standalone links as fallback), plus a three-command "Get
  started" section, use-case cards and a six-question FAQ; accessibility pass
  (skip link, `:focus-visible` styles, `prefers-reduced-motion` support).
- **FAQ page** in the documentation (`docs/faq.md`, wired into the site nav).
- **`serving/.env.example`**: every supported environment variable documented
  with its default and security meaning (API key, CORS origins, log level,
  RAG tuning knobs, provider settings) — no real secrets, shapes only.
- **SBOM release assets**: tag-gated releases now attach CycloneDX SBOMs for
  the RAG assistant and the serving API requirements next to the release notes.

### Fixed — accuracy & type safety
- **Landing live-demo embeds repaired**: framing the `huggingface.co/spaces`
  page is blocked for external sites, so the embeds now target the documented
  direct Space runtime hosts (`<owner>-<space>.hf.space/?embed=true`) behind a
  wake-up state that checks the public Spaces API and swaps the iframe in the
  moment a free-tier Space finishes cold-starting (auto-retry every 20 s,
  manual "Check again", standalone links as fallback).
- **README Testing block repaired**: the RAG line had accumulated a corrupted
  duplication from earlier edits (three command variants glued together);
  rebuilt as the single correct command, and the per-project test counts are
  synced with verified values (RAG suite = 188 passing locally and in CI).
- **Serving layer is mypy-clean**: explicit `None`-guards narrow the optional
  service handles after `ensure_ready()` (runtime behaviour unchanged, 40
  serving tests still green), enforced by a new **type-check job** in the
  Tests workflow.

### Maintenance
- Dependabot PRs merged after green CI: numpy, pydantic, nltk, gradio and
  faiss-cpu minimum-version bumps, plus `actions/upload-artifact` v4 → v7.

## [2.12.0] — 2026-11-23

### Added — portfolio front door
- **Landing page on Vercel**: a single-page, dependency-free portfolio site
  (`landing/index.html`) — hero with the reproducibility stats, live-demo
  cards (both HF Spaces + the API Live tour), six project cards carrying the
  real evaluation numbers, an SVG strip of the serving pipeline and
  Engineering-Decision teasers linking to the ADR page. Deployed to
  https://abolfazlrwm-ml-portfolio.vercel.app
- **Auto-deploy**: GitHub Actions redeploys `landing/` to Vercel on every
  change (`landing-deploy.yml`), with the Vercel credentials wired as
  repository secrets and a post-deploy smoke check of the alias.
- **Wiring**: the repository homepage now points at the landing page and the
  README badge row leads with a live Portfolio badge.

## [2.11.0] — 2026-11-23

### Added — engineering transparency
- **Engineering Decision Records**: a new docs page (`docs/adr.md`, also in
  the site nav) captures the *why* behind the load-bearing choices — RRF over
  learned fusion, BM25 written from scratch with Persian-aware tokenisation,
  the E5-small default and its dimension contract test, network-free CI with
  a fake embedder + mock LLM, the bounded re-rank stage, bilingual
  prompt-injection guardrails, the two-layer answer cache, SSE streaming +
  per-stage Prometheus metrics, honest-numbers discipline (the stock
  project's OOS ROC-AUC 0.53 stays published on purpose), the raw-NumPy
  autograd engine, the Pyodide/WASM static Space and the unified serving API.
- **Weekly link check** (lychee): internal + external links across README and
  docs are validated on a schedule — informational and non-blocking, report
  attached to the run summary and as an artifact.
- **Repo hygiene**: `.gitattributes` (LF normalisation, binary markers for
  datasets/images, generated artifacts excluded from the language bar) and
  `.editorconfig` (consistent whitespace across editors).

### Changed
- **README badge row** now carries CodeQL, Python 3.12 and Ruff badges; the
  duplicate plain Tests badge is retired.

## [2.10.1] — 2026-11-22

### Fixed
- **Embedding default restored to `intfloat/multilingual-e5-small`**: the
  live API capture exposed a 768-vs-384 dimension drift against every
  published artifact (static Space embeddings, storage meta, Hit@1 evals).
  A contract test now pins the default so config and published artifacts
  can never silently diverge again.

### Added
- **API Live tour docs page**: the committed `openapi.json` snapshot
  rendered as a real Swagger UI, plus verbatim captured responses from a
  running session — health, spam 0.948, a cited hybrid RAG answer with
  per-stage timings, an SSE stream chunk and Prometheus metrics.
- **Governance**: `.github/CODEOWNERS` with the default review policy;
  `CITATION.cff` re-synced to the release tag (was stuck at v2.6.0).

### Docs
- Hugging Face now gates Docker/Gradio Spaces behind PRO (402 observed in
  the deploy attempt) — hosting notes on the Space card and deployment §2b;
  the packaged Space stays ready for when PRO is available.

## [2.10.0] — 2026-11-22

### Added — PDF ingestion (roadmap item, closed)
- The RAG data loader now accepts **`.pdf` alongside `.txt` / `.md`**:
  per-page extraction via `pypdf` (lazy import — text-only installs never
  pay for it), pages joined with blank lines so the chunker treats them
  naturally. Scanned / image-only PDFs (no extractable text) are skipped
  **with a visible stderr warning** instead of silently indexing an empty
  document. 4 new tests (187 total) using a hand-built minimal-PDF
  fixture — no extra test dependency; `pypdf` wired into the CI job and
  `requirements.txt`.

### Added — live-demo experience
- **Live-demo gallery at the top of the README**: real screenshots
  captured from the two running Spaces (a cited Persian RAG answer on an
  overfitting question; TinyGPT generating Persian text in-browser),
  each click-through to the live app. The 1.1 MB stale `demo.gif` is
  retired in favour of the crisp product shots.
- **The API layer gets a deployable demo**: `hf-space-serving/` packages
  the FastAPI stack as a Hugging Face **Docker Space** (port 7860) with
  the RAG index + E5 model cache **pre-baked at build time** — the Space
  is warm the moment it reports Running. `scripts/deploy_serving_space.py`
  assembles the exact COPY set, validates it, and uploads;
  `make space-deploy-api` is the one-command entry point. Deployment
  shape documented in `docs/deployment.md` §2b.
- Repository metadata refreshed: description now reflects the full
  portfolio (325 tests, 11 CI jobs) and topics include fastapi,
  prometheus, autograd.

### Fixed — embedding default drift (caught during the live API capture)
- Rebuilding the index and asking the API a real Persian question exposed
  that `RAGConfig.embedding_model` had drifted to **e5-base (768-dim)**
  while every published artifact is **e5-small (384-dim)** — the static
  Space's precomputed embeddings, the committed `storage/meta.json`
  dimension and the evaluated Hit@1 numbers. The default is back to
  `intfloat/multilingual-e5-small`, pinned by a contract test so it
  cannot silently drift again.

### Added — the API layer gets a live tour (no hosting required)
- **`API Live` docs page** (`docs/api-live.md`): the real Swagger UI
  (rendered from a committed `openapi.json` snapshot, try-it-out disabled
  on the static site) plus **verbatim captured responses** from a running
  session — `GET /v1/health` showing graceful degradation (rag+sms up,
  stock 503), `POST /v1/sms/classify` at `p(spam)=0.948` in 1 ms, a cited
  Persian RAG answer with per-stage timings (`bm25: 3ms, dense: 22ms`),
  the SSE event stream (`sources` -> `token` x3 -> `done`) and the
  Prometheus exposition. Raw captures are committed under
  `docs/assets/api-demo/`; the README live-demo section carries the
  screenshot and the run-locally commands.
- **Hugging Face hosting reality documented**: Docker/Gradio Spaces on
  free cpu-basic now require a PRO subscription (402 Payment Required —
  hit while deploying `hf-space-serving/`). The Space package stays ready
  with an explicit note; the no-cost demo paths are the two static Spaces
  and the API Live page.

## [2.9.0] — 2026-11-18

### Added — platform consistency pass
Every project now meets the same bar: structured code, CI, lint, docs.

- **ai-text-detector joins the platform**: its own CI job
  (`ai-text-detector`), lint-gate membership (8 auto-fixable violations
  fixed), and a MkDocs page (`docs/ai-text-detector.md`) in the nav.
  A full retraining run reproduced the README numbers exactly (linear
  SVM hybrid, accuracy 0.897 / F1 0.899 / ROC-AUC 0.964); the stale
  "already trained and committed" claim in its README was corrected —
  the artifact stays out of git by the repo's policy, and training
  takes about a minute.
- **sms-spam modernized** from a single script into the standard
  `src/` + `tests/` shape: lazy NLTK data (no network at import),
  `train_model()` that returns its metrics dict, a committed 228 KB
  artifact, 7 deterministic unit tests, its own CI job and a docs page.
  The full retrain via the new package reproduces the original numbers
  *exactly* (0.9749 / 0.9872 / CV 0.979, spam P/R/F1 0.97/0.84/0.90,
  best `C=10`); `serving/` was pointed at the new artifact path
  (all 40 serving tests green).
- **Developer experience**: `Makefile` (`make test` / `lint` /
  `coverage` / `docs-serve` / `api` / `up` / `bench` / `space-deploy` —
  each mirroring what CI runs) and `.pre-commit-config.yaml` pinning
  ruff + hygiene hooks; CONTRIBUTING documents both.
- **Security**: CodeQL SAST workflow (python + javascript-typescript,
  `security-extended`, weekly schedule) alongside the existing
  bandit + pip-audit gates, and a **coverage gate** on the RAG suite
  (`--cov-fail-under=90`, measured 92.5%).
- **Mermaid architecture diagrams** of the full RAG loop (guardrails →
  cache → hybrid retrieval → re-rank → LLM → metrics) on the repo
  landing page and in `docs/rag/architecture.md`; mkdocs superfences
  configured to render them.

### Fixed
- Stale `sms-spam/spam.csv` dataset path and `spam_classifier.py`
  invocation in the root README; serving's "artifact missing" hints now
  point at the real train command.

## [2.8.2] — 2026-11-16

### Changed — the TinyGPT Space ships as a Static Space
- Hugging Face no longer hosts new Gradio Spaces on free accounts
  (creation returns `402 Payment Required`; only **Static Spaces** are
  free). Instead of paying for PRO or dropping the demo, the Space now
  runs **entirely in the visitor's browser**: Pyodide loads Python +
  NumPy in WebAssembly, fetches the vendored `src/` stack and the 2 MB
  checkpoint from the Space, and executes the *unchanged* repo code.
  Same URL, zero hosting cost, no server.
- Verified end-to-end: the browser-side generation with seed 7 /
  T=0.8 / top-k=12 produces **bit-identical text** to the CPython run,
  confirming the WASM path and sampling determinism across platforms.
- `hf-space-tiny-gpt/` now holds `index.html` + `app.js` + `style.css`
  (Persian RTL UI, Vazirmatn font, examples, seed-repeatable controls);
  `scripts/deploy_tiny_gpt_space.py` creates the Space with
  `space_sdk="static"`.

## [2.8.1] — 2026-11-16

### Added — live demo for TinyGPT
- **Hugging Face Space** [`Abol0pati/tiny-gpt-fa`](https://huggingface.co/spaces/Abol0pati/tiny-gpt-fa):
  Persian prompt → the committed 2 MB float64 checkpoint
  continues it, with temperature / top-k / length / seed controls and
  deterministic, seed-repeatable output. First shipped as a Gradio app;
  switched to a static, browser-side build in v2.8.2 after HF's free-tier
  change (see above).
- `hf-space-tiny-gpt/` in the repo holds the Space app verbatim, and
  `scripts/deploy_tiny_gpt_space.py` deploys it in one command
  (`HF_TOKEN=... python scripts/deploy_tiny_gpt_space.py`).
- Live-demo badges on the root README, the project README and the docs
  page; Space paths join the ruff lint gate.

## [2.8.0] — 2026-11-16

### Added — tiny-gpt-from-scratch (new project)
- **A complete language-modelling stack against raw NumPy**: a tape-based
  reverse-mode autograd engine, a decoder-only transformer (pre-LN
  blocks, causal multi-head attention, ReLU FFN), bias-corrected Adam, a
  char-level tokenizer and train/sample CLIs — **no PyTorch, no JAX**.
- **Every primitive is pinned against central-difference numerical
  gradients** (float64; observed max errors 1e-10 … 4e-09), plus graph
  semantics: gradient accumulation across tensor reuse, un-broadcasting
  to parent shapes, causal-mask isolation. The checks caught two real
  bugs during development (LayerNorm γ/β reduction axes; reference
  cycles in the graph that OOM-killed long runs).
- **Trained for real**: 249k params on the RAG corpus's 9,665 Persian
  chars, 600 Adam steps in 65 s on CPU — train loss 4.89 → 1.22, val
  2.74 (memorisation of a tiny corpus, reported honestly); committed
  `artifacts/` hold the loss history, samples and tokenizer. 32 tests.

### Changed — recommender-system
- **Matrix factorization landed** (the roadmap item): `ALSRecommender`
  (alternating ridge solves, bias folded into the factors, seeded) and
  `SVDRecommender` (global-mean fill + rank-15 truncation) with
  cold-start fallbacks, on the shared `BaseRecommender` interface —
  14 synthetic CI-safe tests including exact rank-k recovery.
- **Interface unification + real fixes**: the data loader now owns the
  `user_id`/`item_id` naming and can download MovieLens
  (`download=True` / `python -m src.data_loader`); `main.py` was
  rewired to the `BaseRecommender` family (it passed a pivot into a
  ratings-DataFrame API) and evaluates four models on a per-user split;
  User-Based CF similarity now runs on **mean-centered** rating vectors
  as the README always claimed; the real-data test bounds its ranking
  metrics to a fixed 100-user sample (full-user P@K is an hours-long
  scan).
- Real four-model comparison on MovieLens: Item-CF RMSE **0.875** ·
  ALS 0.914 · User-CF (centered) 0.896 · SVD 0.992 — all in the
  published 0.87–0.95 baseline band, with the un-tuned-ALS honesty
  stated.

### CI
- `tests.yml` gains **TinyGPT** (numpy+pytest) and **Recommender**
  (numpy/pandas/sklearn/scipy) jobs; the ruff gate now covers both new
  projects' `src/` and `tests/`.

### Docs
- New MkDocs pages `docs/tiny-gpt.md` and `docs/recsys.md` under a
  "From scratch" section; root README project table and test counts
  updated.

## [2.7.0] — 2026-11-15

### Added — evaluation
- **Golden set expanded 30 → 100 QA pairs** (`evaluation/qa_pairs.json`):
  70 new Persian questions grounded in the corpus — new sub-topics plus
  paraphrase-style variants of existing topics, mirroring real traffic
  (15–19 per document). The per-document coverage surfaces failure modes
  the 30-pair set could hide.
- **Dataset integrity tests + retrieval regression gate**
  (`tests/test_eval_dataset.py`): uniqueness, schema, per-document
  coverage and substantive gold answers are pinned; the gate runs the
  exact `evaluate.py` path (fake backend, hybrid + lexical rerank) and
  keeps the committed baseline from drifting silently
  (hit@1 ≥ 0.90, hit@3 ≥ 0.98, MRR ≥ 0.93).
- **Per-question rows artifact + tool** (`evaluation/build_eval_rows.py`
  → `evaluation/results/eval_rows.json`): rank of the expected document
  per question, per retrieval mode, plus the RAGAS-style generation rows
  — the raw material for error analysis, recomputed in-repo.
- **Error-analysis notebook** (`evaluation/notebooks/error_analysis.ipynb`,
  pre-executed, deterministic) and its written companion
  `docs/rag/error-analysis.md`: failure families computed from real runs,
  not anecdotes.

### Analysis highlights (CI-reproducible baseline, n=100)
- **Lexical re-ranker: hybrid hit@1 0.81 → 0.92 — 11 fixes, 0 regressions.**
- BM25 is the strongest single channel (hit@1 0.92, hit@3 1.00); the dense
  channel is deliberately weak under the fake hash embedder.
- The single top-3 miss is an **RRF dilution case**: a sparse-rank-1
  document fused out when the dense channel has no signal.
- Residual rank-2/3 cases are **cross-document topic overlap** (CNN in
  docs 02 vs 04; the «الگو» false friend) — the designed fix is the
  neural cross-encoder (`RAG_RERANKER=cross-encoder`).
- Generation (extractive, n=100): context precision 0.768, context recall
  0.934, faithfulness 1.000.

### Changed — docs
- `docs/rag/evaluation.md`: golden-set section, committed-reports table
  and reproduce commands updated; `docs/rag/error-analysis.md` added to
  the MkDocs nav; README evaluation tables now show the 100-pair baseline
  alongside the historical real-embedding numbers.

## [2.6.0] — 2026-11-14

### Added — rag-farsi-assistant
- **True token streaming end-to-end** (`src/llm/base.py`,
  `src/llm/openai_provider.py`, `src/llm/ollama_provider.py`,
  `src/pipeline.py`): `LLMProvider.stream()` yields incremental text
  deltas. The default implementation buffers `generate()` into one delta,
  so *every* provider is stream-capable out of the box; the
  OpenAI-compatible provider parses the real SSE protocol
  (`stream=True`, `data:` chunks, `[DONE]` sentinel, keep-alive lines
  skipped) and the Ollama provider parses its NDJSON chat stream. Deltas
  concatenate byte-for-byte to the `generate()` reply — the invariant the
  answer cache relies on.
- **`RAGPipeline.answer_stream()`**: the streaming twin of `answer()` —
  same guardrail policy (`block` refuses before retrieval and the LLM;
  `flag` attaches the injection report to both the `sources` and `done`
  events), same cache identity (exact TTL and semantic-cache hits serve
  without re-entering the LLM; the streamed answer is cached on
  completion). Yields `sources → token* → done` events whose token
  fragments join to exactly what `answer()` returns; cached, extractive
  and refused answers are re-chunked into small word-group deltas so
  progressive rendering never stalls.

### Added — serving
- **Real SSE streaming on `/v1/rag/ask`** (`stream=true`): the router maps
  pipeline events 1:1 onto SSE frames — `sources` (grounding plus the
  injection report when flagged), `token` deltas, `done` (`took_ms`,
  `request_id`, cache outcome, timings/query meta) — and refreshes the
  Prometheus business metrics from the `done` event. Mid-stream failures
  surface as an `error` SSE event carrying the shared
  `{code, message, hint}` contract instead of a dropped connection.
- **Release automation** (`.github/workflows/release.yml`): pushing a
  `v*` tag re-runs the RAG + serving suites on the tagged commit, extracts
  the matching `CHANGELOG.md` section and publishes the GitHub release —
  the changelog is the single source of release notes.
- **`ruff` lint gate** (`ruff.toml`): pinned high-signal rule set
  (pycodestyle errors, pyflakes, import sorting) across both packages and
  both test suites, independent of ruff's evolving defaults; `py3.11`
  joins the RAG test matrix (3.11–3.13).
- **`CITATION.cff`**: citation metadata for academic use.

### Fixed
- Lint cleanup across 20 files: unused imports/variables removed, import
  order normalised, a dead assignment in `SemanticCache.lookup()` dropped.

## [2.5.0] — 2026-11-13

### Added — rag-farsi-assistant
- **Prompt-injection guardrails** (`src/guardrails.py`, OWASP LLM01):
  deterministic bilingual (fa/en) rule set — instruction override, prompt
  exfiltration, filter bypass, jailbreak lexicon, credential fishing — with
  weighted scoring (capped at 1.0) and a configurable threshold. Policies on
  `RAG_GUARDRAILS`: `flag` (default: answer anyway, attach
  `meta["injection"]` with score + matched rules) or `block` (refuse before
  retrieval and the LLM with a grounded Persian refusal). Weak lexicon
  matches need corroboration, so benign questions containing «نادیده» stay
  below the threshold — pinned by false-positive tests.
- **LexicalReranker** (`src/rerank.py`): offline, dependency-free pointwise
  re-ranker — rarity-weighted query-term coverage over the candidate batch
  (`w(t) = log(1 + N/df(t))`). Same `BaseReranker` call site as the neural
  cross-encoder, so swapping is a config change. Available as
  `RAG_RERANKER=lexical`.
- **nDCG@k metric** (`evaluation/metrics.py`): binary-relevance nDCG
  alongside Hit@k / MRR in the retrieval harness.

### Changed — evaluation
- `evaluate.py --compare` adds a `hybrid+rerank` column (hybrid candidates
  re-ordered by the lexical re-ranker on the shared index; `--no-rerank` to
  skip). On the CI-reproducible baseline it lifts hybrid hit@1 0.80 → 0.90
  and MRR 0.894 → 0.944, matching BM25 while fusing both signals — see the
  new committed report `evaluation/results/eval_report_ci.{md,json}`.
- Test suites grew 132 → 162 (rag) and 34 → 36 (serving): guardrail rules +
  pipeline policies, reranker scoring, nDCG fixtures, API meta contract.

### Added — repository
- **MkDocs documentation site** (`mkdocs.yml` + `docs/`, Material theme,
  strict mode): RAG architecture / retrieval / evaluation / guardrails,
  serving endpoints & observability, deployment shapes, stock methodology —
  all numbers pulled from the committed reports. Deployed to GitHub Pages on
  every push touching `docs/` via the new `Docs` workflow
  (build `--strict` → `actions/deploy-pages`, concurrency-guarded).

## [2.4.0] — 2026-11-11

### Added — rag-farsi-assistant
- **Semantic answer cache** (`src/semantic_cache.py`): the exact-match TTL
  cache upgraded with embedding-similarity lookup — a paraphrase whose folded
  question is cosine-similar >= threshold (default 0.92) to a cached one is
  served with a single query embedding instead of the full retrieval +
  generation path. Namespaces fold retrieval settings into the cache identity,
  byte-equal vectors short-circuit to similarity 1.0 (immune to float
  rounding), and near-miss similarities are reported so threshold tuning is
  measurable. Off by default; enable with `RAG_SEMANTIC_CACHE=1`.
- `meta` blocks carry `cache_similarity` on semantic hits; `pipeline.stats()`
  exposes the cache counters (kind, threshold, hits/misses/hit_rate).

### Added — serving/
- **RAG business metrics** on `/v1/metrics`:
  `rag_cache_requests_total{result=hit|miss|off}` and
  `rag_stage_duration_seconds` histograms (`stage=retrieve|generate`),
  recorded from the pipeline meta block into the injectable registry
  (`app.state.metrics`), not the module singleton.

### Added — observability & tooling
- **Prometheus + Grafana compose stack** (`--profile observability`): scrape
  config for the API's zero-dependency metrics endpoint, Grafana
  provisioning-as-code (datasource + dashboard) and the provisioned
  `RAG API Overview` dashboard — cache hit rate, p50/p95, per-route traffic,
  5xx rate, per-stage latency and cache outcomes, all plain PromQL.
- **Offline latency benchmark** (`serving/bench.py`): drives the real app
  over an ASGI transport (fake embedder, extractive answers, no network)
  across health / cache-off / cache-exact / cache-semantic; the committed
  first report (`serving/benchmarks/report.md`, n=200 c=10) shows the exact
  cache capped at the repeat share (84% hit rate) while the semantic cache
  absorbs the paraphrases too (96%).

### Changed
- CI: the RAG suite now runs on Python 3.12 **and** 3.13 (fail-fast off) with
  pytest-cov — term-missing in the job log, `coverage.xml` artifact from the
  3.12 run. New `security` job: bandit (medium+ severity gates) over the two
  shipped packages and pip-audit against a fresh venv holding exactly the
  serving runtime; the whole workflow also runs weekly (Mondays 05:00 UTC).
- Fixed a broken `branches:` push filter in the workflow.
- `hashlib` calls use `usedforsecurity=False` (the MD5 hashing-trick tokens
  and SHA1 cache keys are not security primitives) — bandit-clean.
- serving version bumped to 2.4.0; compose image tags aligned.

### Meta
- 194 tests across the three suites (RAG 132, stock 28, serving 34) — up
  from 171. READMEs, `.env.example` and roadmap updated.

## [2.3.0] — 2026-11-11

### Added — rag-farsi-assistant
- **Bilingual query understanding** (`src/query.py`): every question is
  folded into the exact canonical form the BM25 tokenizer produces (NFC,
  Arabic->Persian characters, ZWNJ stripped, casefolded), profiled for
  Persian/Latin script mix, and expanded with cross-language counterparts
  from a curated ML glossary («بیش‌برازش» <-> overfitting, رانش داده <-> data
  drift, ...). Expansion feeds the **lexical sub-query only** — the dense
  sub-search embeds the visitor's original wording via the new
  `HybridRetriever(embed_text=...)`, so the evaluated E5 behaviour and the
  published golden-set numbers are untouched.
- **Stage tracing** (`src/observability.py::Trace`): cumulative per-stage
  timings for dense / bm25 / rrf / rerank plus candidate counts, attached
  to every answer as a `meta` block.
- **Zero-dependency Prometheus metrics** (`MetricsRegistry`): counters and
  histograms rendering the text exposition format (v0.0.4) from scratch —
  sorted escaped labels, cumulative buckets, +Inf/sum/count series,
  thread-safe. No `prometheus_client`.
- **TTL + LRU answer cache** (`src/cache.py`): thread-safe, injectable
  clock, hit/miss/expiry/eviction stats. Cache identity = folded question +
  retrieval settings + index size; disabled by default (`cache_ttl = 0`)
  so evaluation stays deterministic.

### Added — serving/
- **`GET /v1/metrics`** exposing the registry in Prometheus text format.
- **`X-Request-ID` middleware**: echoes the caller's id or generates a
  `uuid4` hex, logged per request; `http_requests` counters and
  `http_request_duration_seconds` histograms per method / route template /
  status (bounded label cardinality).
- **RAG `meta` block** in the `ask` response (JSON) and the SSE `done`
  event: request id, cache hit/miss/off, per-stage timings in ms and the
  query-expansion terms that were appended.

### Fixed
- `RAGService._build` degrades a missing heavy backend (e.g. no
  sentence-transformers) to the usual `503` + fix-it hint instead of a
  stack trace.
- Metric route labels are version-stable across FastAPI releases
  (0.12x reports mounted paths on `scope["route"]`, 0.16x reports
  router-relative ones) — the middleware re-attaches the URL prefix.

### Meta
- 171 tests across three CI jobs (RAG 112, stock 28, serving 31) — up from
  121. Roadmap and READMEs updated; `serving` version bumped to 2.3.0.

## [2.2.0] — 2026-11-06

### Added — serving/ (new top-level project)
- **FastAPI serving layer** exposing all three model families behind one
  versioned API: `POST /v1/rag/ask` (JSON **and SSE streaming**),
  `POST /v1/sms/classify`, `GET /v1/stock/signal`, `GET /v1/health`.
- **Clean degradation**: services probe their own artifacts; missing
  models/indexes answer `503` with a machine-readable error code and a
  fix-it hint instead of a stack trace (unknown ticker → `404 NOT_FOUND`).
- **Optional API-key guard** (`SERVING_API_KEY` → `X-API-Key` header; health
  stays open for probes), CORS, per-request `X-Process-Time-Ms`.
- Injectable `ServiceRegistry` — the 21-test suite runs network-free in ~2s
  by swapping fakes in, and additionally exercises the real registry's
  unavailable paths against an empty root.

### Added — deployment
- **Multi-stage Dockerfile** (builder venv → slim non-root runtime with
  healthcheck) plus a `docker-compose.yml` stack: `api` + optional `ollama`
  and `streamlit` profiles; Streamlit image via a new
  `rag-farsi-assistant/Dockerfile`.
- **Hugging Face Spaces demo** (`hf-space/`): standalone Gradio app with E5
  dense retrieval, cited extractive answers and an automatic lexical
  fallback — ready to push to a Space for a live CV link.

### Changed — stock-movement-ml
- Trained models are now persisted (`src/train.py::persist_models` →
  `models/{TICKER}_{name}.joblib`) so the API can serve signals without
  retraining; covered by a round-trip test (28 tests, up from 27).

### Meta
- CI gained a third job (`serving-api`) — 121 tests total across three jobs.
- README: new Serving API + HF Spaces sections, roadmap and releases updated.

## [2.1.0] — 2026-11-05

### Added — rag-farsi-assistant
- **Hybrid retrieval**: BM25 (Okapi) implemented from scratch with
  Persian-aware tokenisation (Arabic Yeh/Keh normalisation, ZWNJ handling,
  built-in stopword list) — `src/bm25.py`.
- **Reciprocal Rank Fusion** (`src/hybrid.py`) combining dense and sparse
  rankings, with three switchable retrieval modes: `dense` / `sparse` / `hybrid`
  (`RAG_RETRIEVAL_MODE`, `--mode`, Streamlit sidebar).
- **Optional cross-encoder re-ranking hook** (`src/rerank.py`, e.g.
  `BAAI/bge-reranker-v2-m3`) behind a lazy import.
- **RAGAS-style evaluation suite** (`evaluation/metrics.py`): context
  precision, context recall, faithfulness, answer relevancy — deterministic,
  judge-free, fully reproducible.
- Golden QA set expanded from 10 to **30 pairs** (5 per corpus document) with
  gold answers; evaluation reports stored under `evaluation/results/`.
- 12 new test modules-cases covering BM25 ranking, Persian normalisation, RRF
  hand-computed scores, mode switching, reranker plumbing and the eval
  metrics (72 tests total, up from 33).

### Measured (`intfloat/multilingual-e5-base`, 30-pair golden set)
- hybrid (RRF): Hit@1 **0.967**, MRR **0.983** — best overall;
- dense (E5 + MMR): Hit@1 0.933, Hit@2/3 1.000, MRR 0.967;
- sparse (BM25): Hit@1 0.933, Hit@3 1.000, MRR 0.961 — dense and sparse each
  miss a different question and RRF recovers both;
- generation suite: doc hit rate 1.000, context precision 0.942,
  context recall 0.979, faithfulness 1.000, answer relevancy 0.846
  (extractive answer mode, scored with the E5 cosine).

## [2.0.0] — 2026-11-02

### Added
- Repository-level CI (GitHub Actions) running the RAG and stock test suites
  on every push/PR.
- Portfolio README indexing all five projects with real headline metrics.
- Root `.gitignore` for caches, secrets and artifacts.
- `sms-spam` renamed into its own folder with a proper script and README
  (Accuracy 0.975, ROC-AUC 0.987).

### Changed
- Master branches reorganised: five self-contained projects sharing one
  documented convention (`src/` + `tests/` + README per project).

## [1.0.0] — 2026-10-13

### Added
- Initial portfolio: `rag-farsi-assistant` v1 (E5 + FAISS + MMR + dual LLM
  provider, tagged `rag-v1.0.0`) and `stock-movement-ml` v1.1 (20 indicators,
  walk-forward backtest, tagged `stock-v1.1.0`).
