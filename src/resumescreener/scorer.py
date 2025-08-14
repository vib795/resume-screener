# src/resumescreener/scorer.py
from typing import Dict, Any, List, Tuple
import numpy as np

from .config import SETTINGS              # <-- use SETTINGS, not WEIGHTS/THRESHOLDS
from .index.store import IndexStore
from .models.embedder import Embedder

# ----------------- similarity helpers -----------------

def jaccard_over_text(a: str, b: str, k: int = 6) -> float:
    """
    Rough Jaccard over word k-grams (mirrors MinHash config).
    """
    aw = a.lower().split()
    bw = b.lower().split()
    if len(aw) < k or len(bw) < k:
        return 0.0
    sa = set(" ".join(aw[i:i+k]) for i in range(len(aw) - k + 1))
    sb = set(" ".join(bw[i:i+k]) for i in range(len(bw) - k + 1))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(1, len(sa | sb))

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-8)
    b = b / (np.linalg.norm(b) + 1e-8)
    return float(np.dot(a, b))

# ----------------- main scoring -----------------

def score_resume(doc: Dict, layout: Dict, store: IndexStore, embedder: Embedder) -> Dict[str, Any]:
    """
    Score an uploaded (already-normalized) resume against the index.

    Pipeline for scoring text:
      1) (Optionally) mask PII -> "[EMAIL]" "[PHONE]" "[URL]"
      2) Remove those placeholders entirely from BOTH query and candidates
      3) Compute lexical Jaccard and semantic cosine
      4) Fuse scores with configured weights
      5) Map fused score to decision using configured thresholds
    """
    # Import here to avoid potential import cycles
    from .utils.pii import mask_pii_if_enabled, remove_placeholders

    WEIGHTS = SETTINGS.weights
    THRESHOLDS = SETTINGS.thresholds

    # --- query text for scoring (mask then strip placeholders) ---
    text_for_scoring = remove_placeholders(mask_pii_if_enabled(doc["text"]))

    # semantic vec for query
    v_q = np.asarray(embedder.encode([text_for_scoring])[0], dtype="float32")

    # candidate shortlist (semantic+lex signals inside the store)
    cids = store.candidates(doc, layout, k=20)

    scored: List[Tuple[str, float, float, float]] = []  # (cid, total, lex, sem)

    for cid in cids:
        odoc = store.get(cid)
        other_text = remove_placeholders(mask_pii_if_enabled(odoc["text"]))

        # lexical similarity (Jaccard over word 6-grams; keep k consistent with MinHash)
        s_lex = jaccard_over_text(text_for_scoring, other_text, k=6)

        # semantic similarity (cosine)
        v_o = np.asarray(embedder.encode([other_text])[0], dtype="float32")
        s_sem = cosine(v_q, v_o)

        # layout similarity (unused right now; keep 0.0)
        s_lay = 0.0

        # fuse
        s_total = WEIGHTS.w_sem * s_sem + WEIGHTS.w_lex * s_lex + WEIGHTS.w_lay * s_lay
        scored.append((cid, s_total, s_lex, s_sem))

    scored.sort(key=lambda x: x[1], reverse=True)
    top = scored[:5]

    overall = top[0][1] if top else 0.0

    # decision policy (fused thresholds from config)
    if overall >= THRESHOLDS.plagiarized_fused:
        decision = "plagiarized_likely"
    elif overall >= THRESHOLDS.review_fused:
        decision = "needs_review"
    else:
        decision = "unique"

    return {
        "overall_similarity": round(overall * 100, 2),
        "decision": decision,
        "thresholds": THRESHOLDS.model_dump(),
        "weights": WEIGHTS.model_dump(),
        "top_matches": [
            {
                "doc_id": cid,
                "filename": store.get(cid).get("filename", ""),
                "overall": round(s_total * 100, 2),
                "lexical": round(s_lex * 100, 2),
                "semantic": round(s_sem * 100, 2),
            }
            for (cid, s_total, s_lex, s_sem) in top
        ],
    }
