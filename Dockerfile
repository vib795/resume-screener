# syntax=docker/dockerfile:1
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential libgomp1 curl tini \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN useradd -m -u 10001 appuser

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Preload the embedder model so first run is fast
ARG MODEL_NAME=sentence-transformers/all-mpnet-base-v2
ENV MODEL_NAME=${MODEL_NAME}
ENV HF_HOME=/app/.cache/huggingface
RUN python - <<PY
from sentence_transformers import SentenceTransformer
import os
name = os.environ.get("MODEL_NAME")
print("Preloading model:", name)
SentenceTransformer(name)
PY

COPY src ./src
COPY ui ./ui
RUN mkdir -p /app/data/reports

ENV PYTHONPATH=/app/src
EXPOSE 8000

USER appuser
ENTRYPOINT ["/usr/bin/tini", "-g", "--"]
CMD ["uvicorn", "resumescreener.app:app", "--host", "0.0.0.0", "--port", "8000"]
