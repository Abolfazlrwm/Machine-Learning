# One-command developer entry points for the ML portfolio.
# The CI workflows (.github/workflows/) remain the source of truth —
# these targets mirror exactly what CI runs, locally.

PYTHON ?= python3

PROJECTS = rag-farsi-assistant serving tiny-gpt-from-scratch recommender-system ai-text-detector sms-spam stock-movement-ml

.PHONY: help lint fix typecheck audit test coverage docs-build docs-serve api up down bench \
        space-deploy space-deploy-api

help:  ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  \033[33m%-14s\033[0m %s\n", $$1, $$2}'

lint:  ## ruff check with the pinned rule set over the whole tree (same as CI)
	$(PYTHON) -m ruff check .

fix:  ## ruff autofix
	$(PYTHON) -m ruff check --fix .

typecheck:  ## mypy on the serving layer and the RAG package (same as CI)
	$(PYTHON) -m mypy --ignore-missing-imports --python-version 3.12 serving/app
	cd rag-farsi-assistant && $(PYTHON) -m mypy --ignore-missing-imports --python-version 3.12 src

audit:  ## bandit (medium+) on every shipped package + pip-audit of the API runtime
	$(PYTHON) -m bandit -q -ll -r rag-farsi-assistant/src serving/app sms-spam/src \
		stock-movement-ml/src tiny-gpt-from-scratch/src recommender-system/src ai-text-detector/src
	$(PYTHON) -m pip_audit -r serving/requirements.txt --progress-spinner off

test:  ## run every project's unit tests (movie dataset test auto-skips offline)
	@for p in $(PROJECTS); do \
		echo "==> $$p"; \
		(cd $$p && $(PYTHON) -m pytest tests/ -q) || exit 1; \
	done

coverage:  ## RAG assistant tests with the CI coverage invocation
	cd rag-farsi-assistant && $(PYTHON) -m pytest tests/ -q --cov=src --cov-report=term-missing:skip-covered

docs-build:  ## strict mkdocs build (docs.yml parity)
	$(PYTHON) -m mkdocs build --strict --site-dir site

docs-serve:  ## live-reload docs server on :8000
	$(PYTHON) -m mkdocs serve

api:  ## run the FastAPI serving layer locally (from the repo root)
	$(PYTHON) -m uvicorn serving.app.main:create_app --factory --reload --port 8000

up:  ## docker compose: api + ollama + streamlit + prometheus + grafana
	docker compose up -d --build

down:  ## stop the compose stack
	docker compose down

bench:  ## offline latency benchmark for the serving layer
	$(PYTHON) serving/bench.py

space-deploy:  ## redeploy the TinyGPT static Space (needs HF_TOKEN env var)
	$(PYTHON) scripts/deploy_tiny_gpt_space.py

space-deploy-api:  ## deploy the REST API Docker Space (needs HF_TOKEN env var)
	$(PYTHON) scripts/deploy_serving_space.py
