# syntax=docker/dockerfile:1
# HF Spaces (Docker SDK) packaging of the ML portfolio serving layer.
# Same stack as the repo-root Dockerfile, adapted for Spaces:
#   * port 7860 (Spaces' required public port)
#   * the RAG index + E5 model cache are pre-baked at BUILD time, so the
#     Space starts fast instead of downloading the model on the first ask
# NOTE: COPY paths must mirror scripts/deploy_serving_space.py staging.

########################################################################
# Builder — compile the full serving stack into a standalone venv
########################################################################
FROM python:3.15-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
WORKDIR /build

# requirements-docker.txt includes requirements.txt (-r): both must be in the
# build context's working directory or pip cannot resolve the include.
COPY serving/requirements.txt serving/requirements-docker.txt ./
# torch comes from the CPU-only index first: the image serves on CPU, and the
# default PyPI wheel drags in multi-GB CUDA libraries via sentence-transformers.
# NLTK corpora go inside the venv prefix (on NLTK's default search path):
# the SMS service refuses to serve without them instead of silently
# skipping the stop-word/lemmatiser steps the model was trained with.
# --extract: archives are written mode 0600 for the installing account (root
# here); the extracted corpora stay readable by the non-root runtime user.
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --upgrade pip \
 && /opt/venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && /opt/venv/bin/pip install -r requirements-docker.txt \
 && /opt/venv/bin/python -m nltk.downloader -q -e --extract -d /opt/venv/nltk_data stopwords wordnet

########################################################################
# Runtime — slim image, non-root, one command to serve everything
########################################################################
FROM python:3.15-slim

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    ML_REPO_ROOT=/app \
    RAG_EMBEDDING_BACKEND=sentence-transformers \
    HF_HOME=/app/.hf-cache

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv

# Serving layer
COPY serving/__init__.py serving/__init__.py
COPY serving/app ./serving/app

# RAG assistant (source + corpus; index pre-baked below)
COPY rag-farsi-assistant/src ./rag-farsi-assistant/src
COPY rag-farsi-assistant/data ./rag-farsi-assistant/data

# Stock + SMS sources; SMS ships its committed artifact
COPY stock-movement-ml/src ./stock-movement-ml/src
COPY sms-spam ./sms-spam

RUN useradd --create-home appuser \
 && mkdir -p /app/.hf-cache \
 && chown -R appuser:appuser /app
USER appuser

# Pre-bake the RAG index (E5 model downloaded once into HF_HOME) so the
# Space is warm the moment it reports "Running".
RUN python - <<'PY'
import sys
sys.path.insert(0, "/app/rag-farsi-assistant")
from src.config import RAGConfig
from src.pipeline import RAGPipeline

pipeline = RAGPipeline(RAGConfig())
print("pre-baking index:", pipeline.build_index(), flush=True)
PY

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:7860/v1/health', timeout=4).status < 500 else 1)"

CMD ["uvicorn", "serving.app.main:app", "--host", "0.0.0.0", "--port", "7860"]
