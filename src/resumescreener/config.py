# src/resumescreener/config.py
from __future__ import annotations

import os
from pydantic import BaseModel


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return str(val).strip().lower() not in ("0", "false", "no", "")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except Exception:
        return float(default)


def _env_int_or_none(name: str) -> int | None:
    val = os.getenv(name)
    if val is None or str(val).strip() == "":
        return None
    try:
        return int(val)
    except Exception:
        return None


class Weights(BaseModel):
    w_sem: float = _env_float("RESUME_SCREENER_W_SEM", 0.60)
    w_lex: float = _env_float("RESUME_SCREENER_W_LEX", 0.40)
    w_lay: float = _env_float("RESUME_SCREENER_W_LAY", 0.00)


class Thresholds(BaseModel):
    plagiarized_fused: float = _env_float("RESUME_SCREENER_PLAGIARIZED", 0.85)
    review_fused: float      = _env_float("RESUME_SCREENER_REVIEW", 0.48)
    near_dup_sem: float      = _env_float("RESUME_SCREENER_NEAR_SEM", 0.985)
    near_dup_lex: float      = _env_float("RESUME_SCREENER_NEAR_LEX", 0.95)


class Settings(BaseModel):
    embedder_model: str = os.getenv(
        "RESUME_SCREENER_EMBEDDER_MODEL",
        os.getenv("MODEL_NAME", "sentence-transformers/all-mpnet-base-v2"),
    )
    use_pii_masking: bool = _env_bool("RESUME_SCREENER_PII_MASKING", False)
    weights: Weights = Weights()
    thresholds: Thresholds = Thresholds()
    faiss_dim: int | None = _env_int_or_none("RESUME_SCREENER_FAISS_DIM")


SETTINGS = Settings()
