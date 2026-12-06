# Serving API — one FastAPI layer over the ML portfolio

A single versioned HTTP surface (`/v1`) for three model families of this
repository, designed the way production ML services are:

- **Lazy singletons with clean degradation** — every service probes its own
  artifacts (model, index, dataset) on the filesystem. Missing artifacts
  answer `503` with a machine-readable code + fix-it hint; the API boots
  anywhere, including CI.
- **Injectable registry** — `create_app(registry=...)` accepts fakes, which
  is why the whole test-suite runs network-free in ~2s.
- **SSE streaming** for the RAG endpoint, **optional API-key guard**, CORS,
  per-request `X-Process-Time-Ms`, and a stable error envelope on *every*
  error (including 404/405/422/500):
  `{"error": {"code": ..., "message": ..., "hint": ...}}`.
- **Production guards** — request-body cap (413), opt-in per-client rate
  limiting (429 + `Retry-After`), defensive response headers, liveness and
  readiness probes; invalid settings fail at startup.

```
serving/
├── app/
│   ├── main.py        # app factory: routing, auth, CORS, probes, errors, metrics
│   ├── middleware.py  # request-body size limit (pure ASGI)
│   ├── ratelimit.py   # token-bucket rate limiter (opt-in)
│   ├── schemas.py     # pydantic request/response models
│   ├── services.py    # lazy RAG / SMS / stock services + registry
│   ├── exceptions.py  # APIError -> 404/422/502/503 with stable codes
│   └── routers/       # rag.py (ask + SSE), sms.py (single + batch), stock.py
└── tests/             # 163 network-free tests (fakes, real artifacts, packaging)
```

## Endpoints

| Endpoint | Method | Body / Query | Response |
|---|---|---|---|
| `/v1/rag/ask` | POST | `{"question": "...", "top_k": 4, "stream": false}` | `AskResponse` or SSE stream |
| `/v1/sms/classify` | POST | `{"text": "..."}` | `{"label": "spam"/"ham", "probability_spam": ...}` |
| `/v1/sms/classify/batch` | POST | `{"texts": ["...", ...]}` (1–100) | `{"results": [{"label", "probability_spam"}, ...], "model_version": ...}` |
| `/v1/stock/signal` | GET | `?ticker=AAPL` | `{"signal": "up"/"down", "probability_up": ..., "as_of": ...}` |
| `/v1/health` | GET | — | `{"status": "ok"/"degraded", "services": {...}}` |
| `/v1/health/live` | GET | — | `{"status": "alive"}` (liveness probe) |
| `/v1/health/ready` | GET | — | `200 {"status": "ready"}` or `503 {"status": "not_ready"}` (readiness probe) |
| `/v1/metrics` | GET | — | Prometheus text exposition (v0.0.4) — request counters + latency histograms |
| `/` | GET | — | API index (version, endpoint list) |

Every response carries an `X-Request-ID` header (the caller's value is
echoed when it is a well-formed token, otherwise a `uuid4` hex is
generated) and `X-Process-Time-Ms`.
The RAG `ask` response additionally embeds a `meta` block: request id,
answer-cache state (`hit` / `miss` / `off`), per-stage retrieval timings
in milliseconds and the query-expansion terms that were appended.

### RAG ask — JSON

```bash
curl -s localhost:8000/v1/rag/ask \
     -H 'Content-Type: application/json' \
     -d '{"question": "بیش‌برازش چیست و چطور جلوی آن را گرفت؟", "top_k": 4}'
```

```json
{
  "question": "بیش‌برازش چیست و چطور جلوی آن را گرفت؟",
  "answer": "…[1] …[2]",
  "sources": [
    {"title": "01_machine_learning_basics.txt",
     "chunk_id": "01_machine_learning_basics:03",
     "score": 0.9123, "snippet": "…"}
  ],
  "retrieval_mode": "hybrid",
  "took_ms": 148
}
```

### RAG ask — SSE (`"stream": true`)

Since v2.6.0 the stream is *real*: OpenAI-compatible and Ollama providers
yield LLM deltas as they are generated, and the router maps the pipeline's
events 1:1 onto SSE frames. Backends without a streaming protocol still
work — the pipeline re-chunks the ready answer — so the contract is
identical either way:

```
event: sources   → {"sources": [...], "retrieval_mode": "hybrid",
                    "guardrails"/"injection": {...}?}   (flag policy)
event: token     → {"text": "…"}                       (repeated deltas)
event: done      → {"took_ms": 148, "request_id": "…", "cache": "miss",
                    "meta": {timings_ms, query, …}}
event: error     → {"code": "UPSTREAM_ERROR", "message": "…", "hint": "…"}
```

Token deltas concatenate to the full answer; mid-stream failures travel as
`error` events (the 200 status is already on the wire) with the same
`{code, message, hint}` contract as the JSON error model.

```bash
curl -sN localhost:8000/v1/rag/ask -H 'Content-Type: application/json' \
     -d '{"question": "بیش‌برازش چیست؟", "stream": true}'
```

### Stock signal

The stock pipeline persists its trained models (`models/{TICKER}_{name}.joblib`,
written by `src.train.persist_models`). The service recomputes the 20 technical
indicators on the latest cached OHLCV row and returns the next-day signal:

```bash
curl -s "localhost:8000/v1/stock/signal?ticker=AAPL"
# {"ticker":"AAPL","signal":"up","probability_up":0.5734,"model":"Random_Forest",
#  "as_of":"2026-11-05T00:00:00","took_ms":36}
```

## Configuration (environment)

| Variable | Default | Meaning |
|---|---|---|
| `ML_REPO_ROOT` | auto | Repo root (auto-detected two levels up) |
| `SERVING_API_KEY` | unset | If set, the model routes require `X-API-Key` (health, probes, metrics stay open) |
| `SERVING_RATE_LIMIT` | unset (off) | Per-client-IP quota, e.g. `60/minute` → `429` + `Retry-After` |
| `SERVING_MAX_BODY_BYTES` | `1048576` | Request body cap (`0` = off) → `413` |
| `SERVING_REQUIRED_SERVICES` | unset (any) | Services `/v1/health/ready` requires, e.g. `rag,sms` |
| `CORS_ORIGINS` | *(empty — no cross-origin access)* | Comma-separated allowed origins; set explicitly to the front-end's exact origin(s) |
| `RAG_*` | see RAG `.env.example` | All RAG knobs (backend, provider, retrieval mode, …) |
| `RAG_SEMANTIC_CACHE` | `0` | Paraphrase-aware answer reuse via embedding similarity |
| `RAG_SEMANTIC_CACHE_THRESHOLD` | `0.92` | Cosine gate for the semantic cache |

## Docker

The root `Dockerfile` is multi-stage (builder venv → slim runtime, non-root,
built-in healthcheck) and installs the full stack
(`serving/requirements-docker.txt`):

```bash
docker compose up --build             # API on :8000 (RAG + sms + stock)
docker compose --profile llm up       # + Ollama (pull llama3.1 once)
docker compose --profile ui up        # + Streamlit chat on :8501
```

The image installs a CPU-only PyTorch build and bakes in the SMS model
plus the NLTK corpora its preprocessing needs. Volumes: the RAG index
persists in a named volume (it is rebuilt automatically when the corpus,
the embedding model or the chunking settings change); stock data/models
are bind-mounted read-only — produce them on the host first:

```bash
cd stock-movement-ml && python main.py --ticker AAPL   # data/ + models/ + reports/
```

## Observability stack

`GET /v1/metrics` renders the Prometheus text exposition format from the
API's own zero-dependency registry — HTTP counters/latency histograms plus
RAG business series (`rag_cache_requests_total{result=…}`,
`rag_stage_duration_seconds_bucket{stage=…}`). One command wires it to a
provisioned Grafana:

```bash
docker compose --profile observability up
# Grafana  -> http://localhost:3000  (admin / admin — datasource + dashboard auto-provisioned)
# Prometheus -> http://localhost:9090
```

The dashboard (`deploy/grafana/dashboards/rag-overview.json`) tracks cache
hit rate, end-to-end p50/p95, request rate per route, 5xx rate and the
per-stage (retrieve / generate) latency split — every panel is a plain
PromQL query over the metrics the API exports itself.

## Benchmarks

`serving/bench.py` measures the serving path offline — the real FastAPI app
over an in-process ASGI transport, RAG on the deterministic fake embedder
with extractive answers (no network, no model inference):

```bash
python serving/bench.py -n 200 -c 10 --output serving/benchmarks/report.md
```

The committed report (`benchmarks/report.md`) compares health / cache-off /
cache-exact / cache-semantic under an 80%-repeats + 20%-paraphrases workload:
the exact cache tops out at the repeat share while the semantic cache absorbs
the paraphrases too (84% -> 96% hit rate in the first run).

## Tests

```bash
pip install -r serving/requirements-dev.txt
cd serving && python -m pytest tests/ -q   # 163 tests: routes, SSE, auth, limits, probes,
                                           # error envelope, real-artifact parity, packaging
```

With only the lean runtime installed, the real-artifact tests skip; CI runs
the suite twice (lean + full model runtimes) and the full job fails on any skip.
