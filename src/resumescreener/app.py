from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from .parsing.extract import parse_file
from .parsing.normalize import normalize_and_split, normalized_hash
from .models.embedder import Embedder
from .index.store import IndexStore
from .scorer import score_resume
from .config import SETTINGS
from .utils.pii import mask_pii_if_enabled
from .utils.io import ensure_data_dirs
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import numpy as np
from .evidence import similar_bullets, exact_overlap_phrases, build_html_report
import uuid, time, pathlib, os


app = FastAPI(title="Resume Screener API", version="0.1.0")
ensure_data_dirs()
embedder = Embedder(SETTINGS.embedder_model)
store = IndexStore.load(embedder=embedder)

# Make saved reports browseable
app.mount("/reports", StaticFiles(directory="data/reports"), name="reports")
# Serve the UI (static files)
app.mount("/ui", StaticFiles(directory="ui"), name="ui")

def decide_label(best_total: float, best_lex: float, best_sem: float) -> str:
    """
    Inputs are raw 0..1 floats (not percents).
    Tune these to your org’s comfort level.
    """
    # hard gates first (near-dup)
    if best_sem >= 0.98 or best_lex >= 0.95:
        return "plagiarized_likely"

    # fused thresholds
    PLAGIARIZED = 0.85
    REVIEW      = 0.30
    print(f"Decision: total={best_total:.2f}, lex={best_lex:.2f}, sem={best_sem:.2f}")
    if best_total >= PLAGIARIZED:
        return "plagiarized_likely"
    if best_total >= REVIEW:
        return "needs_review"
    return "unique"

@app.get("/")
def home():
    return FileResponse("ui/index.html")

@app.post("/screen")
async def screen_resume(file: UploadFile = File(...)):
    # Accept by extension (works even if curl sends octet-stream)
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in [".pdf", ".docx"]:
        raise HTTPException(status_code=400, detail="Please upload a PDF or DOCX.")
    ct = "application/pdf" if ext == ".pdf" else "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

    raw = await file.read()
    text, layout = parse_file(raw, ct)

    raw_text = text  # keep a copy BEFORE masking
    text = mask_pii_if_enabled(text)
    doc = normalize_and_split(text)
    doc["filename"] = file.filename

    # --- Exact-duplicate gate (masked + raw) ---
    h_masked = normalized_hash(doc["text"])
    h_raw    = normalized_hash(" ".join(raw_text.lower().split()))
    exact_ids = store.text_hash_to_ids.get(h_masked, []) or store.text_hash_to_ids.get(h_raw, [])
    if exact_ids:
        top_matches = [{
            "doc_id": did,
            "filename": store.get(did).get("filename", ""),
            "overall": 100.0, "lexical": 100.0, "semantic": 100.0
        } for did in exact_ids[:5]]
        return JSONResponse({
            "overall_similarity": 100.0,
            "decision": "plagiarized_likely",
            "top_matches": top_matches
        })
    # -------------------------------------------

    # Normal scoring via scorer.py
    result = score_resume(doc, layout, store, embedder)

    # Ensure filenames present
    for m in result.get("top_matches", []):
        if not m.get("filename"):
            d = store.get(m["doc_id"])
            m["filename"] = d.get("filename", "")

    # Compute a realistic decision from best match
    if result.get("top_matches"):
        best = result["top_matches"][0]
        best_total = best["overall"]  / 100.0
        best_lex   = best["lexical"]  / 100.0
        best_sem   = best["semantic"] / 100.0

        # near-duplicate fallback: force 100% & plagiarized_likely
        if best_sem >= 0.98 or best_lex >= 0.95:
            return JSONResponse({
                "overall_similarity": 100.0,
                "decision": "plagiarized_likely",
                "top_matches": [{
                    "doc_id": best["doc_id"],
                    "filename": best.get("filename", ""),
                    "overall": 100.0,
                    "lexical": round(best_lex*100, 2),
                    "semantic": round(best_sem*100, 2),
                }]
            })

        result["decision"] = decide_label(best_total, best_lex, best_sem)
    else:
        result["decision"] = "unique"

    return JSONResponse(result)


@app.post("/index")
async def index_resume(file: UploadFile = File(...)):
    raw = await file.read()
    text, layout = parse_file(raw, file.content_type)
    text = mask_pii_if_enabled(text)
    doc = normalize_and_split(text)
    doc["filename"] = file.filename
    store.add_document(doc, layout)
    return {"status": "ok"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/persist")
def persist_index():
    store.persist()
    return {"status": "ok", "message": "Index persisted to disk."}

@app.get("/stats")
def stats():
    return {
        "docs_indexed": len(store.docs),
        "sem_vectors": len(store.sem.ids),
        "lay_vectors": len(store.lay.ids),
        "hashes": len(getattr(store, "text_hash_to_ids", {})),  # NEW
    }

@app.post("/screen_with_report")
async def screen_with_report(file: UploadFile = File(...)):
    # Accept by extension (works even if curl sends octet-stream)
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in [".pdf", ".docx"]:
        raise HTTPException(status_code=400, detail="Please upload a PDF or DOCX.")
    ct = "application/pdf" if ext == ".pdf" else "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

    raw = await file.read()
    text, layout = parse_file(raw, ct)

    raw_text = text  # BEFORE masking
    text = mask_pii_if_enabled(text)
    qdoc = normalize_and_split(text)
    qdoc["filename"] = file.filename

    # --- Exact-duplicate gate (masked + raw) ---
    h_masked = normalized_hash(qdoc["text"])
    h_raw    = normalized_hash(" ".join(raw_text.lower().split()))
    exact_ids = store.text_hash_to_ids.get(h_masked, []) or store.text_hash_to_ids.get(h_raw, [])
    if exact_ids:
        top_matches = [{
            "doc_id": did,
            "filename": store.get(did).get("filename", ""),
            "overall": 100.0, "lexical": 100.0, "semantic": 100.0
        } for did in exact_ids[:5]]
        return JSONResponse({
            "overall_similarity": 100.0,
            "decision": "plagiarized_likely",
            "top_match_id": exact_ids[0],
            "top_match_filename": store.get(exact_ids[0]).get("filename", ""),
            "report_path": None,
            "top_matches": top_matches
        })
    # -------------------------------------------

    # Otherwise: score all candidates and pick best
    from .scorer import jaccard_over_text, cosine

    v_q = np.array(embedder.encode([qdoc["text"]])[0])
    cids = store.candidates(qdoc, layout, k=20)
    if not cids:
        return JSONResponse({
            "overall_similarity": 0.0,
            "decision": "unique",
            "message": "No candidates found in index.",
            "report_path": None,
            "top_matches": []
        })

    scored = []
    for cid in cids:
        odoc = store.get(cid)
        s_lex = jaccard_over_text(qdoc["text"], odoc["text"])
        v_o = np.array(embedder.encode([odoc["text"]])[0])
        s_sem = cosine(v_q, v_o)
        s_tot = 0.55 * s_sem + 0.30 * s_lex + 0.15 * 0.0   # adjust weights if you like
        scored.append((cid, odoc, s_tot, s_lex, s_sem))

    scored.sort(key=lambda x: x[2], reverse=True)
    best_cid, best_doc, best_total, best_lex, best_sem = scored[0]

    # near-duplicate fallback: force 100% & plagiarized_likely
    if best_sem >= 0.98 or best_lex >= 0.95:
        top_matches = [{
            "doc_id": best_cid,
            "filename": best_doc.get("filename", ""),
            "overall": 100.0,
            "lexical": round(best_lex*100, 2),
            "semantic": round(best_sem*100, 2),
        }]
        return JSONResponse({
            "overall_similarity": 100.0,
            "decision": "plagiarized_likely",
            "top_match_id": best_cid,
            "top_match_filename": best_doc.get("filename", ""),
            "report_path": None,
            "top_matches": top_matches
        })

    # Build top_matches (with filenames)
    top_matches = [{
        "doc_id": cid,
        "filename": odoc.get("filename", ""),
        "overall": round(s_tot * 100, 2),
        "lexical": round(s_lex * 100, 2),
        "semantic": round(s_sem * 100, 2),
    } for (cid, odoc, s_tot, s_lex, s_sem) in scored[:5]]

    # Evidence (best match only)
    def pick_bullets(d):
        return d["bullets"].get("experience") or d["bullets"].get("projects") or d["bullets"].get("body") or []

    pairs = similar_bullets(pick_bullets(qdoc), pick_bullets(best_doc), embedder, threshold=0.85)
    overlaps = exact_overlap_phrases(qdoc["text"], best_doc["text"], k=6, min_phr_len=25, max_phrases=50)

    html_report = build_html_report(
        qdoc, best_doc,
        scores={"overall": best_total * 100, "lexical": best_lex * 100, "semantic": best_sem * 100},
        bullet_matches=pairs,
        overlap_phrases=overlaps
    )
    reports_dir = pathlib.Path("data/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    rid = f"{int(time.time())}-{uuid.uuid4().hex[:8]}.html"
    path = reports_dir / rid
    path.write_text(html_report, encoding="utf-8")

    # Compute a realistic decision
    decision = decide_label(best_total, best_lex, best_sem)

    return JSONResponse({
        "overall_similarity": round(best_total * 100, 2),
        "decision": decision,
        "top_match_id": best_cid,
        "top_match_filename": best_doc.get("filename", ""),
        "report_path": str(path),
        "top_matches": top_matches
    })

@app.post("/reload_index")
def reload_index():
    global store
    store = IndexStore.load(embedder=embedder)
    return {"status":"ok","docs_indexed":len(store.docs),"hashes":len(getattr(store,"text_hash_to_ids",{}))}
