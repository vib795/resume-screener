from __future__ import annotations
from typing import List, Tuple
import numpy as np
import torch

class CrossEncoderWrapper:
    """
    Thin wrapper around sentence-transformers CrossEncoder.
    Always normalizes outputs to [0, 1] via sigmoid to avoid negative/ >1 scores.
    """
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        # Stable sigmoid
        return 1.0 / (1.0 + np.exp(-x))

    def score_pairs(self, pairs: List[Tuple[str, str]], batch_size: int = 16) -> List[float]:
        raw = self.model.predict(pairs, batch_size=batch_size, convert_to_numpy=True)
        # Some CE models already return ~0..1, others return logits. We unify to [0,1].
        scores01 = self._sigmoid(raw) if (raw.min() < 0.0 or raw.max() > 1.0) else raw
        # Clamp just in case of tiny numeric drift
        scores01 = np.clip(scores01, 0.0, 1.0)
        return [float(s) for s in scores01]
