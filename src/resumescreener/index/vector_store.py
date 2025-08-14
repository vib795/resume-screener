# src/resumescreener/index/vector_store.py
from __future__ import annotations

from typing import List, Sequence, Optional
import numpy as np

class VectorStore:
    """
    Simple dense vector store with FAISS IP (cosine on normalized vectors) if available,
    and a NumPy fallback otherwise.

    API:
      - add(doc_id: str, vec: np.ndarray)
      - add_many(ids: List[str], vecs: np.ndarray)
      - top_k(query_vec: np.ndarray, k: int = 20) -> List[str]

    Notes:
      * We assume vectors are already L2-normalized by the embedder.
      * We keep a copy of vectors in _vectors so the index can be persisted to disk
        (e.g., sem.npy). This mirrors how your store.persist() expects to dump vectors.
    """

    def __init__(self, dim: int):
        self.dim = int(dim)
        self.ids: List[str] = []
        # Keep a materialized matrix for persistence and NumPy fallback search
        self._vectors: np.ndarray = np.empty((0, self.dim), dtype="float32")

        # Try FAISS
        self._use_faiss = False
        self._faiss_index = None
        try:
            import faiss  # type: ignore
            self._faiss = faiss
            # Inner product == cosine for normalized vectors
            self._faiss_index = faiss.IndexFlatIP(self.dim)
            self._use_faiss = True
        except Exception:
            self._faiss = None
            self._faiss_index = None
            self._use_faiss = False

    # ---- Properties used by persist/load ----

    @property
    def vectors(self) -> np.ndarray:
        return self._vectors

    # ---- Mutations ----

    def add(self, doc_id: str, vec: np.ndarray) -> None:
        v = np.asarray(vec, dtype="float32").reshape(1, -1)
        if v.shape[1] != self.dim:
            raise ValueError(f"Vector dim {v.shape[1]} != store dim {self.dim}")

        # Grow materialized matrix
        if self._vectors.size == 0:
            self._vectors = v
        else:
            self._vectors = np.vstack([self._vectors, v])

        # Add to FAISS if available
        if self._use_faiss:
            self._faiss_index.add(v)

        self.ids.append(doc_id)

    def add_many(self, ids: Sequence[str], vecs: np.ndarray) -> None:
        if len(ids) == 0:
            return
        V = np.asarray(vecs, dtype="float32")
        if V.ndim != 2 or V.shape[1] != self.dim:
            raise ValueError(f"Vectors shape {V.shape} incompatible with store dim {self.dim}")

        # Grow materialized matrix
        if self._vectors.size == 0:
            self._vectors = V
        else:
            self._vectors = np.vstack([self._vectors, V])

        # Add to FAISS if available
        if self._use_faiss:
            self._faiss_index.add(V)

        self.ids.extend(list(ids))

    # ---- Query ----

    def top_k(self, query_vec: np.ndarray, k: int = 20) -> List[str]:
        if not self.ids:
            return []

        q = np.asarray(query_vec, dtype="float32").reshape(1, -1)
        if q.shape[1] != self.dim:
            raise ValueError(f"Query dim {q.shape[1]} != store dim {self.dim}")

        k = min(int(k), len(self.ids))

        if self._use_faiss:
            # FAISS IndexFlatIP returns -1 for empty slots if k > db size
            D, I = self._faiss_index.search(q, k)
            idxs = [int(i) for i in I[0] if i != -1]
        else:
            # NumPy fallback: cosine via dot (vectors assumed normalized)
            M = self._vectors
            # If not normalized for some reason, normalize on the fly (cheap for 1 query)
            denom = np.linalg.norm(q) or 1e-12
            qn = q / denom
            sims = (M @ qn.T).ravel()  # shape (N,)
            idxs = np.argsort(-sims)[:k].tolist()

        return [self.ids[i] for i in idxs]

    # ---- Utilities ----

    def __len__(self) -> int:
        return len(self.ids)
