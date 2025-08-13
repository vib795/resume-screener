
import uuid, json
from typing import Dict, Any, List, Tuple
import numpy as np
from pathlib import Path

from .minhash_store import MinhashStore
from .vector_store import VectorStore
from ..parsing.layout import layout_features
from ..parsing.normalize import normalized_hash
from ..models.embedder import Embedder
from ..config import SETTINGS
from ..utils.io import ensure_data_dirs

INDEX_DIR = Path("data/index")

class IndexStore:
    def __init__(self, embedder: Embedder):
        ensure_data_dirs()
        self.text_hash_to_ids: dict[str, list[str]] = {}
        self.embedder = embedder
        self.lex = MinhashStore(threshold=0.3)
        self.sem = VectorStore(dim=SETTINGS.faiss_dim)
        self.lay = VectorStore(dim=16)
        self.docs: Dict[str, Dict[str, Any]] = {}

    def add_document(self, doc: Dict, layout: Dict, doc_id: str | None = None):
        if doc_id is None:
            doc_id = str(uuid.uuid4())
        filename = doc.get("filename", "")
        path = doc.get("path", "")

        self.docs[doc_id] = {
            "filename": filename,
            "path": path,
            "text": doc["text"],
            "sections": doc["sections"],
            "bullets": doc["bullets"],
            "layout": layout,
        }

        # --- NEW: exact-duplicate hash gate data -----------------
        h = normalized_hash(doc["text"])
        self.text_hash_to_ids.setdefault(h, []).append(doc_id)
        # ----------------------------------------------------------

        # lexical
        self.lex.add(doc_id, doc["text"])
        # semantic (whole-doc)
        v = self.embedder.encode([doc["text"]])[0]
        self.sem.add(doc_id, np.array(v))
        # layout
        lv = np.array(layout_features(layout), dtype="float32")
        self.lay.add(doc_id, lv)
        return doc_id


    def candidates(self, doc: Dict, layout: Dict, k: int = 20) -> List[str]:
        ids = set(self.lex.query(doc["text"]))  # lexical
        v = np.array(self.embedder.encode([doc["text"]])[0])
        ids.update([i for i,_ in self.sem.search(v, k=k)])
        lv = np.array(layout_features(layout), dtype='float32')
        ids.update([i for i,_ in self.lay.search(lv, k=k)])
        return list(ids)

    def get(self, doc_id: str) -> Dict:
        return self.docs[doc_id]

    # -------- persistence --------
    def persist(self):
        INDEX_DIR.mkdir(parents=True, exist_ok=True)

        # save docs
        docs_path = INDEX_DIR / "docs.jsonl"
        with docs_path.open("w", encoding="utf-8") as f:
            for doc_id, d in self.docs.items():
                obj = {
                    "id": doc_id,
                    "filename": d.get("filename", ""),
                    "path": d.get("path", ""),
                    "text": d["text"],
                    "sections": d["sections"],
                    "bullets": d["bullets"],
                    "layout": d.get("layout", {})
                }
                f.write(json.dumps(obj) + "\n")

        # save semantic vectors
        np.save(INDEX_DIR / "sem.npy", self.sem.vectors)
        (INDEX_DIR / "sem_ids.json").write_text(json.dumps(self.sem.ids))

        # save layout vectors
        np.save(INDEX_DIR / "lay.npy", self.lay.vectors)
        (INDEX_DIR / "lay_ids.json").write_text(json.dumps(self.lay.ids))

        # save hash index
        (INDEX_DIR / "hash_index.json").write_text(json.dumps(self.text_hash_to_ids))

        return True



    @classmethod
    def load(cls, embedder: Embedder):
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        store = cls(embedder)
        docs_path = INDEX_DIR / "docs.jsonl"
        if not docs_path.exists():
            return store  # nothing to load

        # Load docs and rebuild MinHash lex index
        with docs_path.open("r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                doc_id = obj["id"]
                d = {
                    "filename": obj.get("filename", ""),
                    "path": obj.get("path", ""),
                    "text": obj["text"], 
                    "sections": obj["sections"], 
                    "bullets": obj["bullets"], 
                    "layout": obj.get("layout", {})}
                store.docs[doc_id] = d
                store.lex.add(doc_id, d["text"])

        # Load semantic vectors
        sem_vecs_path = INDEX_DIR / "sem.npy"
        sem_ids_path = INDEX_DIR / "sem_ids.json"
        if sem_vecs_path.exists() and sem_ids_path.exists():
            sem_vecs = np.load(sem_vecs_path).astype("float32")
            with sem_ids_path.open() as f:
                sem_ids = json.load(f)
            store.sem.add_many(sem_ids, sem_vecs)

        # Load layout vectors
        lay_vecs_path = INDEX_DIR / "lay.npy"
        lay_ids_path = INDEX_DIR / "lay_ids.json"
        if lay_vecs_path.exists() and lay_ids_path.exists():
            lay_vecs = np.load(lay_vecs_path).astype("float32")
            with lay_ids_path.open() as f:
                lay_ids = json.load(f)
            store.lay.add_many(lay_ids, lay_vecs)

        # --- NEW: load or rebuild hash index ---
        hash_path = INDEX_DIR / "hash_index.json"
        if hash_path.exists():
            self_hash = json.loads(hash_path.read_text())
        else:
            from ..parsing.normalize import normalized_hash
            self_hash = {}
            for did, d in store.docs.items():
                h = normalized_hash(d["text"])
                self_hash.setdefault(h, []).append(did)
        store.text_hash_to_ids = self_hash
        # ---------------------------------------

        return store

