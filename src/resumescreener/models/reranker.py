# Optional cross-encoder reranker stub
try:
    from sentence_transformers import CrossEncoder
except Exception:
    CrossEncoder = None

class ReRanker:
    def __init__(self, model_name: str | None):
        self.model = CrossEncoder(model_name) if (model_name and CrossEncoder) else None
    def score_pairs(self, pairs):
        if not self.model:
            return [0.0]*len(pairs)
        return self.model.predict(pairs)
