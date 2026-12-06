# Deployment

Three deployment shapes, from zero-dependency to full stack.

## 1. Browser-only static demo (zero infra)

The RAG stack is compiled to static assets (`hf-space-static/`) and runs
**entirely in the browser** on Hugging Face Spaces: pre-computed
embeddings, client-side cosine search fused with a BM25 port, RRF fusion
and the grounded answer renderer. No server, no keys, no cold starts.

**Live:** <https://abol0pati-farsi-rag-assistant.static.hf.space/>

Rebuild the embeddings bundle after changing the corpus (CI fails while
the bundle's chunks no longer match `rag-farsi-assistant/data/`):

```bash
pip install sentence-transformers
python scripts/make_static_embeddings.py           # → hf-space-static/embeddings.json
python scripts/make_static_embeddings.py --check   # verify chunks + vectors are current
```

## 2. Docker (API + Ollama + Streamlit + Prometheus + Grafana)

```bash
# from the repository root
docker compose up --build                       # API on :8000
docker compose --profile llm up                 # + Ollama for real generation
docker compose --profile observability up       # + Prometheus :9090, Grafana :3000
```

The API image is multi-stage, runs as a non-root user, installs a
CPU-only PyTorch build, and bakes in the SMS model with the NLTK corpora
its preprocessing needs (CI builds the image and smoke-tests the running
container on every change to its inputs). Prometheus scrapes
`/v1/metrics`; Grafana ships a provisioned dashboard — see
[Observability](serving/observability.md). Set `GRAFANA_ADMIN_PASSWORD`
before exposing Grafana beyond localhost (the default is `admin`).

### Production checklist

| concern | setting |
|---|---|
| authentication | `SERVING_API_KEY` — required on the model routes when set |
| abuse / cost control | `SERVING_RATE_LIMIT=60/minute` (per client IP → `429` + `Retry-After`) |
| request size | `SERVING_MAX_BODY_BYTES` (default 1 MiB → `413`) |
| real client IPs behind a proxy | `uvicorn ... --proxy-headers --forwarded-allow-ips=<proxy>` |
| orchestrator probes | liveness `GET /v1/health/live`, readiness `GET /v1/health/ready` (`SERVING_REQUIRED_SERVICES=rag,sms`) |
| injection policy | `RAG_GUARDRAILS=block` to refuse flagged questions up front |
| browsers | `CORS_ORIGINS=https://your-frontend.example` (no cross-origin access by default) |
| TLS / HSTS | terminate TLS at the proxy and set HSTS there |

### 2b. The API as a Hugging Face Docker Space

> Hugging Face requires a **PRO subscription** for Docker/Gradio Spaces on
> free cpu-basic hardware (static Spaces remain free). Without PRO the
> create call returns `402 Payment Required`; the package below stays
> ready for when you subscribe, or point any Docker host at
> `hf-space-serving/Dockerfile`.

`hf-space-serving/` packages the same serving stack for Spaces
(`sdk: docker`, port 7860). The image build **pre-bakes the RAG index and
the E5 model cache**, so the Space is warm as soon as it reports Running;
the SMS service ships its committed artifact, and services without
artifacts degrade to a machine-readable `503` instead of crashing. Deploy
with one command (needs a write token):

```bash
HF_TOKEN=hf_... make space-deploy-api
# Swagger UI: https://abol0pati-ml-portfolio-api.hf.space/docs
```

## 3. Local / Streamlit

```bash
cd rag-farsi-assistant
pip install -r requirements.txt
python main.py build          # chunk → embed → persist index
streamlit run app.py          # chat UI with source panels
```

Swap the LLM provider with env vars: `RAG_PROVIDER=ollama` (local, free)
or `RAG_PROVIDER=openai` with any OpenAI-compatible endpoint
(OpenAI / OpenRouter / Groq).

## CI quality gates

| workflow | what it gates |
|---|---|
| `Tests` | ruff over the whole tree; mypy on `serving/app` and the RAG package; the RAG suite on Python 3.11–3.13 with FAISS (coverage gate 90%); every other project's suite; the serving suite twice (lean runtime proves the 503 degrade contract, full runtime runs the real-artifact tests and fails on any skip); `bandit` on every shipped package and `pip-audit` of the API runtime |
| `Docker` | builds the API image and smoke-tests the running container (CPU-only torch, corpora readable by the runtime user, probes, a real classification, an extractive RAG answer) |
| `CodeQL` | Python + JavaScript security-extended analysis |
| `Release` | on a `v*` tag: lint + all seven suites on the tagged commit, then the GitHub release with CycloneDX SBOMs and a SHA-256 manifest |

The docs site deploys automatically on every push to `main` that touches
`docs/` or `mkdocs.yml` (GitHub Pages via `actions/deploy-pages`).
