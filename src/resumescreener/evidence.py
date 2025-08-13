# src/resumescreener/evidence.py
from typing import List, Tuple
import numpy as np, html, re
from .index.minhash_store import shingles as make_shingles

def exact_overlap_phrases(a: str, b: str, k: int = 6, min_phr_len: int = 25, max_phrases: int = 50) -> list[str]:
    sa=set(make_shingles(a,k)); sb=set(make_shingles(b,k))
    out=[p for p in sa & sb if len(p) >= min_phr_len]
    out.sort(key=len, reverse=True)
    return out[:max_phrases]

def similar_bullets(ba: list[str], bb: list[str], embedder, threshold: float = 0.85) -> List[Tuple[int,int,float]]:
    if not ba or not bb: return []
    va=np.array(embedder.encode(ba)); vb=np.array(embedder.encode(bb))
    vb_n=vb/(np.linalg.norm(vb,axis=1,keepdims=True)+1e-8)
    out=[]
    for i,v in enumerate(va):
        vn=v/(np.linalg.norm(v)+1e-8)
        sims = vb_n @ vn
        j=int(np.argmax(sims)); s=float(sims[j])
        if s >= threshold: out.append((i,j,s))
    # keep best unique j
    seen=set(); res=[]
    for i,j,s in sorted(out, key=lambda x:-x[2]):
        if j in seen: continue
        seen.add(j); res.append((i,j,s))
    return res

def _hl(text: str, phrases: list[str]) -> str:
    if not phrases: return html.escape(text)
    esc=html.escape(text); phrases=sorted(set(phrases), key=len, reverse=True)
    pat="("+"|".join(re.escape(html.escape(p)) for p in phrases)+")"
    try:
        return re.sub(pat, lambda m: '<mark class="overlap">'+m.group(0)+'</mark>', esc, flags=re.I)
    except re.error:
        return esc

def build_html_report(qdoc: dict, mdoc: dict, scores: dict, bullet_matches: list[tuple[int,int,float]], overlap_phrases: list[str]) -> str:
    qb = qdoc["bullets"].get("experience") or qdoc["bullets"].get("projects") or qdoc["bullets"].get("body") or []
    mb = mdoc["bullets"].get("experience") or mdoc["bullets"].get("projects") or mdoc["bullets"].get("body") or []
    rows=""
    for i,j,s in bullet_matches:
        qbi=html.escape(qb[i]) if i<len(qb) else ""; mbi=html.escape(mb[j]) if j<len(mb) else ""
        rows+=f"<tr><td>{qbi}</td><td>{mbi}</td><td class='num'>{s:.2f}</td></tr>"
    return f"""<!doctype html><html><head><meta charset='utf-8'><title>Resume Similarity Report</title>
<style>body{{font-family:system-ui;margin:24px}}pre{{white-space:pre-wrap;background:#f8fafc;padding:12px;border-radius:8px;border:1px solid #e2e8f0}}mark.overlap{{background:#fde68a}}td.num{{text-align:right}}</style></head><body>
<h1>Resume Similarity Report</h1>
<div>Overall {scores.get('overall',0):.2f}% · Lex {scores.get('lexical',0):.2f}% · Sem {scores.get('semantic',0):.2f}%</div>
<h2>Exact Overlaps</h2>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:16px">
  <div><h3>Uploaded</h3><pre>{_hl(qdoc['text'], overlap_phrases)}</pre></div>
  <div><h3>Top Match</h3><pre>{_hl(mdoc['text'], overlap_phrases)}</pre></div>
</div>
<h2>Similar Bullets</h2>
<table border="0" width="100%"><thead><tr><th>Uploaded</th><th>Top Match</th><th>Cos</th></tr></thead>
<tbody>{rows or "<tr><td colspan='3'><i>No strong paraphrase matches</i></td></tr>"}</tbody></table>
</body></html>"""
