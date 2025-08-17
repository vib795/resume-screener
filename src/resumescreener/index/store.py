# src/resumescreener/index/store.py
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Dict, List, Iterable

import numpy as np

from ..config import SETTINGS
from ..models.embedder import Embedder
from ..parsing.normalize import normalized_hash
from ..parsing.layout import layout_features
from .minhash_store import MinhashStore
from .vector_store import VectorStore  # assumed to provide add, add_many, top_k, ids, vectors


# Where we persist index artifacts
INDEX_DIR = Path("data/index")
DOCS_JSONL = INDEX_DIR / "docs.jsonl"
SEM_NPY    = INDEX_DIR / "sem.npy"
SEM_IDS    = INDEX_DIR / "sem_ids.json"
LAY_NPY    = INDEX_DIR / "lay.npy"
LAY_IDS    = INDEX_DIR / "lay_ids.json"
HASH_JSON  = INDEX_DIR / "hash_index.json"


class IndexStore:
    """
    In-memory + on-disk stores:
      - docs:            raw doc objects (text/sections/bullets/layout + filename/path)
      - lex (MinHash):   lexical LSH for quick Jaccard neighbor lookups
      - sem (Vector):    dense vector index for semantic neighbors
      - lay (Vector):    optional layout feature vectors (defaults to dim=16)
      - text_hash_to_ids: normalized exact-duplicate text hash -> [doc_ids...]
    """

    def __init__(self, embedder: Embedder):
        self.embedder: Embedder = embedder
        self.docs: Dict[str, Dict] = {}

        # Lexical LSH (MinHash)
        self.lex = MinhashStore(threshold=0.30)

        # Semantic vectors
        dim = (SETTINGS.faiss_dim or embedder.dim)  # auto-detect from embedder if not set
        self.sem = VectorStore(dim=dim)

        # Layout vectors (fixed small feature set; update dim if your layout_features changes)
        self.lay = VectorStore(dim=16)

        # Exact duplicate hash map
        self.text_hash_to_ids: Dict[str, List[str]] = {}

    # -----------------------------
    # Basic accessors
    # -----------------------------

    def get(self, doc_id: str) -> Dict:
        return self.docs[doc_id]

    # -----------------------------
    # Mutations
    # -----------------------------

    def add_document(self, doc: Dict, layout: Dict, doc_id: str | None = None) -> str:
        """
        Adds a single resume to all indexes and returns its doc_id.

        doc must contain:
          - "text", "sections", "bullets"
        Optional (recommended):
          - "filename", "path"
        """
        if doc_id is None:
            doc_id = str(uuid.uuid4())

        filename = doc.get("filename", "")
        path = doc.get("path", "")

        # Cache raw doc
        self.docs[doc_id] = {
            "filename": filename,
            "path": path,
            "text": doc["text"],
            "sections": doc["sections"],
            "bullets": doc["bullets"],
            "layout": layout,
        }

        # Lexical (MinHash)
        self.lex.add(doc_id, doc["text"])

        # Semantic (full-doc embedding)
        v = np.asarray(self.embedder.encode([doc["text"]])[0], dtype="float32")
        self.sem.add(doc_id, v)

        # Layout vector
        lv = np.asarray(layout_features(layout), dtype="float32")
        self.lay.add(doc_id, lv)

        # Exact duplicate text hash
        h = normalized_hash(doc["text"])
        self.text_hash_to_ids.setdefault(h, []).append(doc_id)

        return doc_id

    # -----------------------------
    # Candidates
    # -----------------------------

    def candidates(self, qdoc: Dict, qlayout: Dict, k: int = 20) -> List[str]:
        """
        Candidate shortlist = semantic top-K ∪ lexical LSH hits (order: semantic first).
        """
        qv = np.asarray(self.embedder.encode([qdoc["text"]])[0], dtype="float32")

        # Semantic top-K (VectorStore should return ids ordered by similarity)
        sem_ids: List[str] = self.sem.top_k(qv, k=k)

        # Lexical neighbors via MinHash LSH
        lex_ids: List[str] = self.lex.query(qdoc["text"])

        # Merge (semantic order first), de-dupe, cap at k
        merged: List[str] = []
        seen = set()
        for cid in list(sem_ids) + list(lex_ids):
            if cid not in seen:
                merged.append(cid)
                seen.add(cid)
            if len(merged) >= k:
                break
        return merged

    # -----------------------------
    # Persistence
    # -----------------------------

    def persist(self) -> None:
        """
        Write all artifacts to disk:
          - docs.jsonl
          - sem.npy + sem_ids.json
          - lay.npy + lay_ids.json
          - hash_index.json
        """
        INDEX_DIR.mkdir(parents=True, exist_ok=True)

        # docs.jsonl
        with DOCS_JSONL.open("w", encoding="utf-8") as f:
            for did, d in self.docs.items():
                row = {
                    "id": did,
                    "filename": d.get("filename", ""),
                    "path": d.get("path", ""),
                    "text": d["text"],
                    "sections": d["sections"],
                    "bullets": d["bullets"],
                    "layout": d.get("layout", {}),
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        # semantic vectors
        sem_vecs = np.asarray(getattr(self.sem, "vectors", []), dtype="float32")
        sem_ids = list(getattr(self.sem, "ids", []))
        if len(sem_ids) and sem_vecs.size:
            np.save(SEM_NPY, sem_vecs)
            SEM_IDS.write_text(json.dumps(sem_ids), encoding="utf-8")

        # layout vectors
        lay_vecs = np.asarray(getattr(self.lay, "vectors", []), dtype="float32")
        lay_ids = list(getattr(self.lay, "ids", []))
        if len(lay_ids) and lay_vecs.size:
            np.save(LAY_NPY, lay_vecs)
            LAY_IDS.write_text(json.dumps(lay_ids), encoding="utf-8")

        # exact-dup hash index
        HASH_JSON.write_text(json.dumps(self.text_hash_to_ids), encoding="utf-8")

    # -----------------------------
    # Loader
    # -----------------------------

    @classmethod
    def load(cls, embedder: Embedder) -> "IndexStore":
        """
        Rebuild the store from disk. If some artifacts are missing or incompatible
        (e.g., semantic vector dim changed after switching models), we regenerate them.
        """
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        store = cls(embedder)

        # 1) Load docs and rebuild lexical LSH
        if DOCS_JSONL.exists():
            with DOCS_JSONL.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    doc_id = obj["id"]
                    d = {
                        "filename": obj.get("filename", ""),
                        "path": obj.get("path", ""),
                        "text": obj["text"],
                        "sections": obj["sections"],
                        "bullets": obj["bullets"],
                        "layout": obj.get("layout", {}),
                    }
                    store.docs[doc_id] = d
                    # Rebuild MinHash LSH
                    store.lex.add(doc_id, d["text"])

        # Helper to batch-embed all docs (used if we must regenerate sem vectors)
        def _rebuild_sem_from_docs():
            ids = list(store.docs.keys())
            if not ids:
                return
            vecs = []
            batch = 64
            for i in range(0, len(ids), batch):
                chunk_ids = ids[i:i+batch]
                texts = [store.docs[_id]["text"] for _id in chunk_ids]
                v = np.asarray(store.embedder.encode(texts), dtype="float32")
                vecs.append(v)
            sem_vecs = np.vstack(vecs) if vecs else np.zeros((0, store.sem.dim), dtype="float32")
            store.sem.add_many(ids, sem_vecs)
            # Persist fresh artifacts to disk
            np.save(SEM_NPY, sem_vecs)
            SEM_IDS.write_text(json.dumps(ids), encoding="utf-8")

        # 2) Load semantic vectors (or rebuild if dimension mismatches)
        loaded_sem_ok = False
        if SEM_NPY.exists() and SEM_IDS.exists():
            try:
                sem_vecs = np.load(SEM_NPY).astype("float32")
                sem_ids = json.loads(SEM_IDS.read_text())
                # Validate shape and id alignment
                if sem_vecs.ndim == 2 and sem_vecs.shape[1] == store.sem.dim and len(sem_ids) == sem_vecs.shape[0]:
                    store.sem.add_many(sem_ids, sem_vecs)
                    loaded_sem_ok = True
                else:
                    # Dim mismatch or misalignment → regenerate
                    _rebuild_sem_from_docs()
                    loaded_sem_ok = True
            except Exception:
                # Any read/load error → regenerate
                _rebuild_sem_from_docs()
                loaded_sem_ok = True
        else:
            # Missing files → generate from docs
            _rebuild_sem_from_docs()
            loaded_sem_ok = True

        # 3) Load layout vectors (best-effort; ignore dim mismatches and rebuild if you change layout_features)
        if LAY_NPY.exists() and LAY_IDS.exists():
            try:
                lay_vecs = np.load(LAY_NPY).astype("float32")
                lay_ids = json.loads(LAY_IDS.read_text())
                # Only add if dims match our layout vector store
                if lay_vecs.ndim == 2 and lay_vecs.shape[1] == getattr(store.lay, "dim", lay_vecs.shape[1]) and len(lay_ids) == lay_vecs.shape[0]:
                    store.lay.add_many(lay_ids, lay_vecs)
                # else: silently skip; they will be rebuilt on next indexing run
            except Exception:
                pass

        # 4) Load or rebuild exact-dup hash map
        if HASH_JSON.exists():
            try:
                store.text_hash_to_ids = json.loads(HASH_JSON.read_text())
            except Exception:
                store.text_hash_to_ids = {}
        if not store.text_hash_to_ids:
            # Rebuild from docs if missing
            rebuilt = {}
            for did, d in store.docs.items():
                h = normalized_hash(d["text"])
                rebuilt.setdefault(h, []).append(did)
            store.text_hash_to_ids = rebuilt
            # Persist for next time
            HASH_JSON.write_text(json.dumps(store.text_hash_to_ids), encoding="utf-8")

        return store

