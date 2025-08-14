# src/resumescreener/models/embedder.py
from sentence_transformers import SentenceTransformer
import numpy as np

class Embedder:
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True),
            dtype="float32"
        )

    @property
    def dim(self) -> int:
        # SentenceTransformer has a helper for this
        try:
            return int(self.model.get_sentence_embedding_dimension())
        except Exception:
            # Fallback: compute one embedding and get its length
            return int(len(self.encode(["dim_probe"])[0]))
