
from typing import List, Tuple, Dict
import numpy as np
import faiss

class VectorStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.ids: List[str] = []
        self.vectors = None

    def add(self, doc_id: str, vec: np.ndarray):
        vec = vec.astype('float32').reshape(1, -1)
        if self.vectors is None:
            self.vectors = vec
        else:
            self.vectors = np.vstack([self.vectors, vec])
        self.index.add(vec)
        self.ids.append(doc_id)

    def add_many(self, ids: List[str], vecs: np.ndarray):
        if vecs is None or len(ids) == 0:
            return
        vecs = vecs.astype('float32')
        if self.vectors is None:
            self.vectors = vecs
        else:
            self.vectors = np.vstack([self.vectors, vecs])
        self.index.add(vecs)
        self.ids.extend(ids)

    def search(self, vec: np.ndarray, k: int = 10) -> List[Tuple[str, float]]:
        if self.vectors is None or len(self.ids) == 0:
            return []
        vec = vec.astype('float32').reshape(1, -1)
        scores, idxs = self.index.search(vec, k)
        out = []
        for i, s in zip(idxs[0], scores[0]):
            if i == -1: continue
            out.append((self.ids[i], float(s)))
        return out
