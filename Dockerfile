# syntax=docker/dockerfile:1
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install minimal OS deps
# - libgomp1: used by many ML libs (e.g., sentence-transformers/torch ops)
# - curl + tini: healthcheck & init
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 \
        curl \
        tini \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Create non-root user
RUN useradd -m -u 10001 appuser

# Copy only requirements first (better layer caching)
COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Optional: pre-download the embedding model at build time to avoid cold start
# Pass ARG MODEL_NAME from docker-compose build args
ARG MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2
ENV HF_HOME=/app/.cache/huggingface
RUN python - <<PY
from sentence_transformers import SentenceTransformer
import os
model = os.environ.get("MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
print("Preloading model:", model)
SentenceTransformer(model)
PY

# Copy source and UI
COPY src ./src
COPY ui ./ui
# Create data dir (will be volume-mounted in compose)
RUN mkdir -p /app/data/reports

# Runtime env
ENV PYTHONPATH=/app/src

# Expose port
EXPOSE 8000

# Switch to non-root
USER appuser

# tini as init
ENTRYPOINT ["/usr/bin/tini", "-g", "--"]

# Default command (prod)
CMD ["uvicorn", "resumescreener.app:app", "--host", "0.0.0.0", "--port", "8000"]
