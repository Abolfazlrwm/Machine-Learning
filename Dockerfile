# syntax=docker/dockerfile:1

########################################################################
# Builder — compile the full serving stack into a standalone venv
########################################################################
FROM python:3.12-slim AS builder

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
FROM python:3.12-slim

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    ML_REPO_ROOT=/app \
    RAG_EMBEDDING_BACKEND=sentence-transformers

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv

# Serving layer
COPY serving/__init__.py serving/__init__.py
COPY serving/app ./serving/app

# RAG assistant (source + corpus; the FAISS/BM25 index builds on first start)
COPY rag-farsi-assistant/src ./rag-farsi-assistant/src
COPY rag-farsi-assistant/data ./rag-farsi-assistant/data

# Stock + SMS sources (artifacts are expected as volumes, see compose file)
COPY stock-movement-ml/src ./stock-movement-ml/src
COPY sms-spam ./sms-spam

RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/v1/health', timeout=4).status < 500 else 1)"

CMD ["uvicorn", "serving.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
