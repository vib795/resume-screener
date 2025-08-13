from typing import Dict, Any, List, Tuple
import numpy as np
from .config import WEIGHTS, THRESHOLDS
from .index.store import IndexStore
from .models.embedder import Embedder
from .index.minhash_store import build_minhash, shingles

def jaccard_over_text(a: str, b: str) -> float:
    # Rough Jaccard over word shingles to mirror MinHash
    sa = set(shingles(a, k=6))
    sb = set(shingles(b, k=6))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-8)
    b = b / (np.linalg.norm(b) + 1e-8)
    return float(np.dot(a, b))

def score_resume(doc: Dict, layout: Dict, store: IndexStore, embedder: Embedder) -> Dict[str, Any]:
    text = doc["text"]
    v_doc = np.array(embedder.encode([text])[0])
    cands = store.candidates(doc, layout, k=20)

    scored: List[Tuple[str, float, float, float]] = []  # (id, s_total, s_lex, s_sem)
    for cid in cands:
        other = store.get(cid)
        s_lex = jaccard_over_text(text, other["text"])
        v_other = np.array(embedder.encode([other["text"]])[0])
        s_sem = cosine(v_doc, v_other)
        # naive layout similarity by cosine on fixed 16-d vector kept in lay index (omitted here for speed)
        # For now approximate layout similarity by 0.0; can get from lay index if stored separately.
        s_lay = 0.0
        s_total = WEIGHTS.w_sem * s_sem + WEIGHTS.w_lex * s_lex + WEIGHTS.w_lay * s_lay
        scored.append((cid, s_total, s_lex, s_sem))

    scored.sort(key=lambda x: x[1], reverse=True)
    top = scored[:5]

    overall = top[0][1] if top else 0.0
    decision = "unique"
    if overall >= THRESHOLDS.plagiarized:
        decision = "plagiarized_likely"
    elif overall >= THRESHOLDS.review:
        decision = "needs_review"

    return {
        "overall_similarity": round(overall*100, 2),
        "decision": decision,
        "thresholds": THRESHOLDS.model_dump(),
        "weights": WEIGHTS.model_dump(),
        "top_matches": [
            {
                "doc_id": cid,
                "filename": store.get(cid).get("filename",""),
                "overall": round(s_total*100,2),
                "lexical": round(s_lex*100,2),
                "semantic": round(s_sem*100,2),
            } for (cid, s_total, s_lex, s_sem) in top
        ]
    }
