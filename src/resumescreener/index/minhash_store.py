from datasketch import MinHash, MinHashLSH
import re
from typing import List, Dict

# keep a single source of truth
NUM_PERM = 256      # <-- use 128 if you prefer, but keep consistent
K = 5               # char-5g or word-5g depending on shingles() impl

def shingles(text: str, k: int = K) -> List[str]:
    # WORD 5-grams version (what you currently have). If you switch to char-grams,
    # replace with: s = re.sub(r"\s+", " ", text.lower()); return [s[i:i+k] ...]
    words = re.findall(r"\w+", text.lower())
    return [" ".join(words[i:i+k]) for i in range(max(0, len(words)-k+1))]

def build_minhash(text: str, num_perm: int = NUM_PERM, k: int = K) -> MinHash:
    mh = MinHash(num_perm=num_perm)
    for sh in shingles(text, k=k):
        mh.update(sh.encode("utf8"))
    return mh

class MinhashStore:
    def __init__(self, threshold: float = 0.3, num_perm: int = NUM_PERM):
        self.num_perm = num_perm
        self.lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        self.store: Dict[str, MinHash] = {}

    def add(self, doc_id: str, text: str):
        mh = build_minhash(text, num_perm=self.num_perm, k=K)
        self.store[doc_id] = mh
        self.lsh.insert(doc_id, mh)

    def query(self, text: str) -> List[str]:
        mh = build_minhash(text, num_perm=self.num_perm, k=K)
        return list(self.lsh.query(mh))

    def jaccard(self, a_id: str, b_text: str) -> float:
        a = self.store.get(a_id)
        if not a:
            return 0.0
        b = build_minhash(b_text, num_perm=self.num_perm, k=K)
        return a.jaccard(b)
