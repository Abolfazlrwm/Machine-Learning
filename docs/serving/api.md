# Serving API

`serving/` wraps all three projects behind one FastAPI application with a
versioned REST contract, optional SSE streaming, API-key auth and
Prometheus metrics. The RAG service imports the assistant's modules
directly (no subprocess hop) and degrades cleanly: if a heavy backend is
missing, the endpoint answers **503** with a hint, not a stack trace.

## Endpoints

| method | path | purpose |
|---|---|---|
| `POST` | `/v1/rag/ask` | grounded Persian QA — JSON body `{question, top_k?, stream?}` |
| `POST` | `/v1/sms/classify` | spam/ham classification of one message |
| `POST` | `/v1/sms/classify/batch` | up to 100 messages in one call (`{texts: [...]}`), results in input order |
| `GET` | `/v1/stock/signal?ticker=AAPL` | next-day movement signal for a persisted ticker |
| `GET` | `/v1/health` | aggregate status (`ok` / `degraded`) with per-service availability |
| `GET` | `/v1/health/live` | liveness probe — always `200` while the process serves HTTP |
| `GET` | `/v1/health/ready` | readiness probe — `200` when it can serve traffic, otherwise `503` |
| `GET` | `/v1/metrics` | Prometheus text exposition (request counters, latency histograms, RAG series) |

Tickers must be 1–10 characters from letters, digits and `. - = ^`
(`AAPL`, `BRK-B`, `^GSPC`, `EURUSD=X`); anything else — path separators,
`..`, glob characters — is rejected with `422` before it can reach the
filesystem.

### `/v1/rag/ask` — JSON mode

```bash
curl -s -X POST localhost:8000/v1/rag/ask \
  -H 'content-type: application/json' \
  -d '{"question": "بیش‌برازش چیست؟"}'
```

```json
{
  "question": "بیش‌برازش چیست؟",
  "answer": "بیش‌برازش زمانی رخ می‌دهد که مدل داده آموزش را حفظ کند [1] …",
  "sources": [{"title": "…", "chunk_id": "…", "score": 0.91, "snippet": "…"}],
  "retrieval_mode": "hybrid",
  "took_ms": 34,
  "meta": {
    "request_id": "…",
    "cache": "miss",
    "timings_ms": {"retrieve": 9, "generate": 11},
    "query_expansions": ["overfitting"],
    "mixed_script": false,
    "injection": null
  }
}
```

The `meta` block is the observability contract: cache outcome, per-stage
latency, query-expansion transparency and — when the guardrails flag
something — the [injection report](../rag/safety.md).

### SSE streaming — real-time tokens

`{"stream": true}` switches the response to `text/event-stream`. Since
v2.6.0 the stream is *real*: OpenAI-compatible and Ollama providers yield
LLM deltas as they are generated, and the router maps the pipeline's
events 1:1 onto SSE frames. Backends without a streaming protocol still
work — the pipeline re-chunks the ready answer into small `token` events —
so the contract is identical either way.

| event | payload |
|---|---|
| `sources` | `{sources, retrieval_mode, guardrails?, injection?}` — grounding first, so citations render before the first token |
| `token` | `{text}` — answer fragments; concatenating them reproduces the full answer |
| `done` | `{took_ms, request_id, cache, meta}` — stage timings, query plan, cache outcome |
| `error` | `{code, message, hint?}` — mid-stream failures, same contract as the JSON error model |

A backend that is unavailable *before* the stream starts (missing index,
invalid configuration, missing dependencies) is answered with a real
`503` JSON error instead of a `200` stream — clients, proxies and
monitors see the true status.

```bash
curl -N -X POST localhost:8000/v1/rag/ask \
  -H 'content-type: application/json' \
  -d '{"question": "بیش‌برازش چیست؟", "stream": true}'
```

## Errors

Every error — including routing errors (`404`, `405`), validation errors
(`422`) and unexpected server errors (`500`) — has the same shape:

```json
{"error": {"code": "SERVICE_UNAVAILABLE", "message": "…", "hint": "…"}}
```

| status | code | when |
|---|---|---|
| 401 | `UNAUTHORIZED` | `SERVING_API_KEY` is set and `X-API-Key` is missing or wrong |
| 404 | `NOT_FOUND` | unknown path, or no persisted artifacts for a ticker |
| 405 | `METHOD_NOT_ALLOWED` | wrong HTTP method (the `Allow` header lists valid ones) |
| 413 | `PAYLOAD_TOO_LARGE` | request body above `SERVING_MAX_BODY_BYTES` |
| 422 | `VALIDATION_ERROR` | schema violation; `details` lists `loc` / `msg` / `type` per field (the submitted values are not echoed back) |
| 422 | `INVALID_INPUT` | semantically invalid value inside the service (e.g. a malformed ticker) |
| 429 | `RATE_LIMITED` | per-client quota exhausted; honour the `Retry-After` header |
| 500 | `INTERNAL_ERROR` | unexpected failure; the body carries the `request_id` to quote in a bug report |
| 502 | `UPSTREAM_ERROR` | the LLM provider failed (details are logged server-side, not returned) |
| 503 | `SERVICE_UNAVAILABLE` | a model's artifacts, dependencies or configuration are missing; `hint` says how to fix it |

Every response also carries `X-Request-ID` (your value is echoed when it
matches `[A-Za-z0-9._:-]{1,128}`, otherwise a fresh id is minted),
`X-Process-Time-Ms`, and the defensive headers `X-Content-Type-Options:
nosniff`, `X-Frame-Options: DENY` and `Referrer-Policy: no-referrer`;
`/v1` responses add `Cache-Control: no-store`.

## Configuration

| env | default | meaning |
|---|---|---|
| `SERVING_API_KEY` | unset | require `X-API-Key` on the model routes (health, probes and metrics stay open) |
| `SERVING_RATE_LIMIT` | unset (off) | per-client-IP quota, e.g. `60/minute`, `5/second`, `1000/hour` → `429` + `Retry-After` |
| `SERVING_MAX_BODY_BYTES` | `1048576` | request body cap in bytes (`0` disables) → `413` |
| `SERVING_REQUIRED_SERVICES` | unset (any) | comma list (`rag,sms,stock`) that `/v1/health/ready` requires; default: at least one available |
| `CORS_ORIGINS` | empty (no cross-origin access) | comma-separated exact origins allowed from browsers |
| `SERVING_LOG_LEVEL` | `INFO` | log verbosity |
| `ML_REPO_ROOT` | auto-detected | repository root used to locate model artifacts |
| `RAG_*` | see `rag-farsi-assistant/.env.example` | retrieval, embedding, provider and guardrail knobs (validated at startup) |

Invalid values (an unparsable rate limit, an unknown service name, an
out-of-range `RAG_*` knob) fail fast at startup or surface as `503` with
a hint — never as silently different behaviour. Behind a reverse proxy,
start uvicorn with `--proxy-headers --forwarded-allow-ips=<proxy ip>` so
rate limiting sees real client IPs.

## Run it

```bash
# from the repository root (the app imports the RAG/SMS/stock projects by path)
pip install -r serving/requirements.txt          # lean API: degrades to 503s
pip install -r serving/requirements-docker.txt   # full model stack
uvicorn serving.app.main:app --reload            # http://localhost:8000/docs

# or the containerised stack (API + optional Ollama/UI/observability)
docker compose up --build
```
