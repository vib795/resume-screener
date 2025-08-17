# src/resumescreener/scorer.py
from __future__ import annotations

from typing import Dict, Any, List, Tuple
import numpy as np

from .config import SETTINGS
from .index.store import IndexStore
from .models.embedder import Embedder
from .utils.pii import mask_pii_if_enabled, remove_placeholders
from .utils.chunk import word_chunks

from .config import SETTINGS
W = SETTINGS.weights
T = SETTINGS.thresholds

# ----------------- similarity helpers -----------------

def jaccard_over_text(a: str, b: str, k: int = 6) -> float:
    """
    Rough Jaccard over word shingles to mirror MinHash behavior.
    Returns a value in [0,1].
    """
    aw = a.lower().split()
    bw = b.lower().split()
    if len(aw) < k or len(bw) < k:
        return 0.0
    sa = set(" ".join(aw[i:i + k]) for i in range(len(aw) - k + 1))
    sb = set(" ".join(bw[i:i + k]) for i in range(len(bw) - k + 1))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(1, len(sa | sb))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cosine similarity in [0,1] after normalization.
    """
    a = a / (np.linalg.norm(a) + 1e-8)
    b = b / (np.linalg.norm(b) + 1e-8)
    # raw cosine is [-1,1]; clamp to [0,1] just in case of numeric blur
    return float(np.clip(np.dot(a, b), 0.0, 1.0))


# ----------------- cross-encoder (lazy import + normalization) -----------------

_xenc = None


def _get_cross_encoder():
    """
    Lazy-loads the cross encoder and guarantees scores will be normalized
    to [0,1] inside the wrapper.
    """
    global _xenc
    if _xenc is None:
        from .models.cross_encoder import CrossEncoderWrapper
        _xenc = CrossEncoderWrapper(SETTINGS.cross_encoder.model_name)
    return _xenc


# ----------------- main scoring -----------------

def score_resume(doc: Dict, layout: Dict, store: IndexStore, embedder: Embedder) -> Dict[str, Any]:
    """
    1) Shortlist candidates (store.candidates)
    2) Compute lexical & semantic scores on full text
    3) Optionally re-rank top docs using passage-level cross-encoder
    4) Fuse + thresholds -> decision
    """
    WEIGHTS = SETTINGS.weights
    THRESH = SETTINGS.thresholds

    # --- query text for scoring (mask then strip placeholders like [EMAIL], [PHONE]) ---
    text_for_scoring = remove_placeholders(mask_pii_if_enabled(doc["text"]))

    # semantic vec for query (whole-doc)
    v_q = np.asarray(embedder.encode([text_for_scoring])[0], dtype="float32")

    # candidate shortlist (semantic+lex signals inside the store)
    cids = store.candidates(doc, layout, k=20)

    scored: List[Tuple[str, float, float, float]] = []  # (cid, total, lex, sem)
    per_candidate: Dict[str, Dict[str, float]] = {}     # keep parts for optional rerank

    for cid in cids:
        other = store.get(cid)
        other_text = remove_placeholders(mask_pii_if_enabled(other["text"]))

        s_lex = jaccard_over_text(text_for_scoring, other_text, k=6)
        v_o = np.asarray(embedder.encode([other_text])[0], dtype="float32")
        s_sem = cosine(v_q, v_o)

        s_lay = 0.0  # layout not used in fused score currently
        s_total = WEIGHTS.w_sem * s_sem + WEIGHTS.w_lex * s_lex + WEIGHTS.w_lay * s_lay
        s_total = float(np.clip(s_total, 0.0, 1.0))  # keep in [0,1]

        scored.append((cid, s_total, s_lex, s_sem))
        per_candidate[cid] = {"lex": s_lex, "sem": s_sem, "lay": s_lay, "total": s_total}

    scored.sort(key=lambda x: x[1], reverse=True)
    top = scored[:5]

    # ----------------- Optional rerank with cross-encoder on passages -----------------
    if SETTINGS.cross_encoder.enabled and top:
        C = SETTINGS.chunking

        # Build query chunks (masking already done)
        q_chunks = word_chunks(text_for_scoring, max_tokens=C.max_tokens, stride=C.stride)
        # Cap query chunk count for perf
        if len(q_chunks) > 20:
            q_chunks = q_chunks[:20]

        reranked: List[Tuple[str, float]] = []
        for (cid, s_total, s_lex, s_sem) in top:
            other_text = remove_placeholders(mask_pii_if_enabled(store.get(cid)["text"]))
            d_chunks = word_chunks(other_text, max_tokens=C.max_tokens, stride=C.stride)

            # If either side has no chunks, keep original total
            if not q_chunks or not d_chunks:
                reranked.append((cid, s_total))
                continue

            # Bi-encoder prefilter with the same embedder (fast)
            v_qc = np.asarray(embedder.encode(q_chunks), dtype="float32")
            v_dc = np.asarray(embedder.encode(d_chunks), dtype="float32")
            v_qc = v_qc / (np.linalg.norm(v_qc, axis=1, keepdims=True) + 1e-8)
            v_dc = v_dc / (np.linalg.norm(v_dc, axis=1, keepdims=True) + 1e-8)

            top_pairs: List[Tuple[int, int, float]] = []  # (q_idx, d_idx, cos)
            # Pick topK doc-chunks per query-chunk via cosine
            for qi in range(v_qc.shape[0]):
                sims = v_dc @ v_qc[qi]  # [n_doc_chunks], in [-1,1]; clamp to [0,1]
                sims = np.clip(sims, 0.0, 1.0)
                k = max(1, C.topk_per_query_chunk)
                idx = np.argpartition(sims, -k)[-k:]
                for di in idx:
                    top_pairs.append((qi, int(di), float(sims[di])))

            # Sort best pairs and limit by budget
            top_pairs.sort(key=lambda t: t[2], reverse=True)
            top_pairs = top_pairs[:SETTINGS.cross_encoder.max_pairs_per_doc]

            # Cross-encode those pairs (returns [0,1] after wrapper normalization)
            if top_pairs:
                xenc = _get_cross_encoder()
                ce_pairs = [(q_chunks[qi], d_chunks[di]) for (qi, di, _) in top_pairs]
                ce_scores = xenc.score_pairs(ce_pairs, batch_size=16)
                ce_doc = float(np.max(ce_scores))  # max works well for plagiarism evidence
            else:
                ce_doc = 0.0

            # Blend into fused score and clamp to [0,1]
            alpha = float(SETTINGS.cross_encoder.weight)  # e.g., 0.30
            fused = (1.0 - alpha) * s_total + alpha * ce_doc
            fused = float(np.clip(fused, 0.0, 1.0))

            per_candidate[cid]["xenc"] = ce_doc
            per_candidate[cid]["total_reranked"] = fused
            reranked.append((cid, fused))

        reranked.sort(key=lambda x: x[1], reverse=True)
        # Map back lex/sem from per_candidate, but use reranked totals
        top = [
            (
                cid,
                per_candidate[cid].get("total_reranked", per_candidate[cid]["total"]),
                per_candidate[cid]["lex"],
                per_candidate[cid]["sem"],
            )
            for (cid, _) in reranked[:5]
        ]

    # ----------------- Decision -----------------
    overall = top[0][1] if top else 0.0
    overall = float(np.clip(overall, 0.0, 1.0))  # final guard

    best_lex = top[0][2] if top else 0.0
    best_sem = top[0][3] if top else 0.0

    # Near-duplicate overrides
    if best_sem >= THRESH.near_dup_sem or best_lex >= THRESH.near_dup_lex:
        decision = "plagiarized_likely"
    else:
        if overall >= THRESH.plagiarized_fused:
            decision = "plagiarized_likely"
        elif overall >= THRESH.review_fused:
            decision = "needs_review"
        else:
            decision = "unique"

    # ----------------- Response -----------------
    return {
        "overall_similarity": round(overall * 100.0, 2),
        "decision": decision,
        "thresholds": {
            **THRESH.model_dump(),
            "xenc_weight": SETTINGS.cross_encoder.weight if SETTINGS.cross_encoder.enabled else 0.0,
        },
        "weights": SETTINGS.weights.model_dump(),
        "top_matches": [
            {
                "doc_id": cid,
                "filename": store.get(cid).get("filename", ""),
                "overall": round(s_total * 100.0, 2),
                "lexical": round(s_lex * 100.0, 2),
                "semantic": round(s_sem * 100.0, 2),
            }
            for (cid, s_total, s_lex, s_sem) in top
        ],
    }
