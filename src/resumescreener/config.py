from pydantic import BaseModel
from typing import Optional

class Weights(BaseModel):
    w_sem: float = 0.55
    w_lex: float = 0.30
    w_lay: float = 0.15

class Thresholds(BaseModel):
    plagiarized: float = 0.85
    review: float = 0.75
    min_overlap_tokens: int = 150

class Settings(BaseModel):
    embedder_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    cross_encoder: Optional[str] = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    faiss_dim: int = 384
    use_pii_masking: bool = True
    boilerplate_path: str = "data/boilerplate_phrases.txt"

WEIGHTS = Weights()
THRESHOLDS = Thresholds()
SETTINGS = Settings()
