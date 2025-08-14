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

# src/resumescreener/evidence.py
def build_html_report(
    qdoc: dict,
    best_doc: dict,
    scores: dict,
    bullet_matches: list[tuple[str, str, float]],   # (uploaded_bullet, match_bullet, sim[0..1])
    overlap_phrases: list[str],                      # exact overlap phrases (strings)
) -> str:
    """
    Build a side-by-side HTML report:
      - Exact overlaps (or soft keyword overlaps if exact is sparse) are highlighted green
      - Differences are dimmed
      - Similar bullet pairs are shown with inline token highlights and cosine score
      - Press 'H' in the report to toggle highlighting on/off

    Expects helpers defined in this module:
      _highlight_text(text, phrases)
      _shared_keywords(a, b, min_len=3, top_k=150)
      _highlight_tokens(text, tokens)
      _diff_inline(a, b) -> (html_a, html_b)
    """
    q_text = qdoc.get("text", "")
    o_text = best_doc.get("text", "")

    # Prefer exact phrase highlighting (from shingles). If too sparse, fall back to soft keywords.
    if overlap_phrases and len(overlap_phrases) >= 3:
        q_hi = _highlight_text(q_text, overlap_phrases)
        o_hi = _highlight_text(o_text, overlap_phrases)
        explain_mode = "Exact phrase overlaps"
    else:
        soft_tokens = _shared_keywords(q_text, o_text, min_len=3, top_k=150)
        q_hi = _highlight_tokens(q_text, soft_tokens)
        o_hi = _highlight_tokens(o_text, soft_tokens)
        explain_mode = "Shared keyword overlaps"

    # Build bullet-row HTML
    bullet_rows = []
    for qa, ob, sim in bullet_matches:
        a_hi, b_hi = _diff_inline(qa, ob)
        bullet_rows.append(f"""
          <tr>
            <td class="mono">{a_hi}</td>
            <td class="mono">{b_hi}</td>
            <td class="score">{sim:.2f}</td>
          </tr>
        """)

    # ----------------- Styles & header -----------------
    css = """
    <style>
      :root {
        --bg: #ffffff;
        --ink: #0f172a;          /* slate-900 */
        --ink-2: #334155;        /* slate-700 */
        --muted: #64748b;        /* slate-500 */
        --line: #e5e7eb;         /* gray-200 */
        --panel: #ffffff;
        --overlap: #d3f9d8;      /* green-100 */
        --badge: #f3f4f6;        /* gray-100 */
      }
      * { box-sizing: border-box; }
      body { margin: 16px; color: var(--ink); background: var(--bg);
             font-family: system-ui,-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif; }
      h1 { margin: 0 0 8px 0; font-size: 28px; }
      h3 { margin: 0 0 8px 0; font-size: 16px; }
      h4 { margin: 8px 0; font-size: 14px; color: var(--muted); }
      .meta { color: var(--muted); margin-bottom: 16px; }
      .badge { display: inline-block; padding: 4px 10px; border-radius: 999px;
               background: var(--badge); margin-right: 8px; font-size: 12px; }
      .kpi { font-weight: 700; }
      .cols { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; align-items: start; }
      .panel { border: 1px solid var(--line); border-radius: 10px; padding: 12px; background: var(--panel); }
      .mono { white-space: pre-wrap; font-family: ui-monospace, Menlo, Consolas, "SF Mono", monospace; line-height: 1.44; }
      .overlap { background: var(--overlap); }
      .nonoverlap { color: var(--ink-2); }
      .tbl { width: 100%; border-collapse: collapse; }
      .tbl th, .tbl td { border-bottom: 1px solid var(--line); padding: 8px; vertical-align: top; }
      .tbl th { text-align: left; color: var(--ink-2); font-weight: 600; }
      .score { white-space: nowrap; text-align: right; color: var(--ink-2); }
      .hint { color: var(--muted); font-size: 12px; margin-top: 6px; }
      /* toggle */
      .no-highlight .overlap { background: transparent; }
      .no-highlight .nonoverlap { color: inherit; }
      .callout { color: var(--muted); font-size: 12px; }
    </style>
    """

    head = f"""
    <h1>Resume Similarity Report</h1>
    <div class="meta">
      <span class="badge">Overall <span class="kpi">{scores.get("overall", 0):.2f}%</span></span>
      <span class="badge">Lex <span class="kpi">{scores.get("lexical", 0):.2f}%</span></span>
      <span class="badge">Sem <span class="kpi">{scores.get("semantic", 0):.2f}%</span></span>
      <span class="badge">Mode: {explain_mode}</span>
      <span class="callout">Press <strong>H</strong> to toggle highlighting</span>
    </div>
    """

    # ----------------- Exact/Soft Overlaps section -----------------
    exact = f"""
    <div class="panel">
      <h3>Exact Overlaps</h3>
      <div class="cols">
        <div>
          <h4>Uploaded</h4>
          <div class="mono">{q_hi}</div>
        </div>
        <div>
          <h4>Top Match</h4>
          <div class="mono">{o_hi}</div>
        </div>
      </div>
      <div class="hint">Green = overlap; gray = unique text.</div>
    </div>
    """

    # ----------------- Similar Bullets (optional) -----------------
    bullets = ""
    if bullet_rows:
        bullets = f"""
        <div class="panel" style="margin-top:12px;">
          <h3>Similar Bullets</h3>
          <table class="tbl">
            <thead>
              <tr><th>Uploaded</th><th>Top Match</th><th>Sim</th></tr>
            </thead>
            <tbody>
              {''.join(bullet_rows)}
            </tbody>
          </table>
          <div class="hint">Bullets are inline-highlighted on shared tokens; Sim = cosine similarity.</div>
        </div>
        """

    # Toggle highlighting with 'H'
    script = """
    <script>
      document.addEventListener('keydown', (e) => {
        if ((e.key||'').toLowerCase() === 'h') {
          document.body.classList.toggle('no-highlight');
        }
      });
    </script>
    """

    return f"<!doctype html><html><head><meta charset='utf-8'>{css}</head><body>{head}{exact}{bullets}{script}</body></html>"

# src/resumescreener/evidence.py
import re, html

def _merge_intervals(spans):
    if not spans: 
        return []
    spans = sorted(spans)
    merged = [list(spans[0])]
    for s, e in spans[1:]:
        if s > merged[-1][1]:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)
    return [(s, e) for s, e in merged]

def _find_phrase_spans(text: str, phrases: list[str]) -> list[tuple[int,int]]:
    """Find case-insensitive occurrences of phrases; return merged [start,end) spans."""
    low = text.lower()
    spans = []
    for p in phrases:
        if not p: 
            continue
        pl = p.lower()
        for m in re.finditer(re.escape(pl), low):
            spans.append((m.start(), m.end()))
    return _merge_intervals(spans)

def _highlight_text(text: str, phrases: list[str]) -> str:
    """Wrap overlap phrases in <span class='overlap'>, everything else in 'nonoverlap'."""
    if not text:
        return ""
    spans = _find_phrase_spans(text, phrases)
    if not spans:
        return f"<span class='nonoverlap'>{html.escape(text)}</span>"

    out = []
    last = 0
    for s, e in spans:
        if s > last:
            out.append(f"<span class='nonoverlap'>{html.escape(text[last:s])}</span>")
        out.append(f"<span class='overlap'>{html.escape(text[s:e])}</span>")
        last = e
    if last < len(text):
        out.append(f"<span class='nonoverlap'>{html.escape(text[last:])}</span>")
    return "".join(out)

def _diff_inline(a: str, b: str) -> tuple[str, str]:
    """
    Soft inline highlighter for bullet pairs: highlight shared tokens (case-insensitive).
    Keeps it simple and fast (token set overlap).
    """
    def mark(s: str, keep: set[str]) -> str:
        tokens = re.findall(r"\w+|\W", s, flags=re.UNICODE)
        parts = []
        for t in tokens:
            if t.strip() and t.lower() in keep:
                parts.append(f"<span class='overlap'>{html.escape(t)}</span>")
            else:
                parts.append(f"<span class='nonoverlap'>{html.escape(t)}</span>")
        return "".join(parts)

    ta = set(w.lower() for w in re.findall(r"\w+", a))
    tb = set(w.lower() for w in re.findall(r"\w+", b))
    keep = ta & tb
    return mark(a, keep), mark(b, keep)

# src/resumescreener/evidence.py
import string

_STOP = {
    # light English stoplist (expand as needed)
    "the","a","an","and","or","for","to","of","in","on","with","by","at","from","as","is","are",
    "was","were","be","been","this","that","these","those","it","its","their","our","your","i",
    "we","they","you","he","she","them","his","her","our","your","but","if","then","else",
}

def _tokenize_keep_tech(s: str) -> list[str]:
    # keep programming tokens like C#, C++, Node.js, etc.
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    # words, plus tokens like c#, c++, node.js, aws, gcp
    toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9+\-#\.]{1,}", s)
    return toks

def _shared_keywords(a: str, b: str, min_len: int = 3, top_k: int = 120) -> list[str]:
    ta = [t.lower() for t in _tokenize_keep_tech(a)]
    tb = [t.lower() for t in _tokenize_keep_tech(b)]
    ta = [t for t in ta if len(t) >= min_len and t not in _STOP]
    tb = [t for t in tb if len(t) >= min_len and t not in _STOP]
    # count and intersect
    ca = {}
    for t in ta: ca[t] = ca.get(t,0) + 1
    cb = {}
    for t in tb: cb[t] = cb.get(t,0) + 1
    common = set(ca) & set(cb)
    # score shared tokens by frequency and length
    scored = sorted(common, key=lambda t: (ca[t]+cb[t], len(t)), reverse=True)
    return scored[:top_k]

def _highlight_tokens(text: str, tokens: list[str]) -> str:
    if not tokens:
        return f"<span class='nonoverlap'>{html.escape(text)}</span>"
    # build a single regex like (aws|kubernetes|postgresql|react)
    # sort longer first to avoid partial shadowing
    pats = sorted(set(tokens), key=len, reverse=True)
    rx = re.compile(r"(" + "|".join(re.escape(p) for p in pats) + r")", flags=re.IGNORECASE)
    parts = []
    last = 0
    for m in rx.finditer(text):
        s, e = m.span()
        if s > last:
            parts.append(f"<span class='nonoverlap'>{html.escape(text[last:s])}</span>")
        parts.append(f"<span class='overlap'>{html.escape(text[s:e])}</span>")
        last = e
    if last < len(text):
        parts.append(f"<span class='nonoverlap'>{html.escape(text[last:])}</span>")
    return "".join(parts)
