# src/resumescreener/evidence.py
from typing import List, Tuple, Sequence, Any
import numpy as np
import html
import re

# --- PII placeholders to ignore in highlighting/overlap ---
PII_PLACEHOLDERS = {"[EMAIL]", "[PHONE]", "[LINKEDIN]", "[GITHUB]", "[URL]"}

# ----------------------- Utilities -----------------------

def _coerce_text(x: Any) -> str:
    """Return a safe string for highlighting; int/None-safe, normalized whitespace."""
    if x is None:
        return ""
    s = str(x)
    return " ".join(s.split())

def _strip_pii_placeholders(s: str) -> str:
    """Remove PII placeholders so they don't produce fake overlaps."""
    if not s:
        return s
    out = s
    for p in PII_PLACEHOLDERS:
        out = out.replace(p, "")
    return " ".join(out.split())

def _prep(s: Any) -> str:
    """Coerce and strip placeholders."""
    return _strip_pii_placeholders(_coerce_text(s))

# -------------------- Lexical Evidence -------------------

from .index.minhash_store import shingles as make_shingles

def exact_overlap_phrases(a: str, b: str, k: int = 6, min_phr_len: int = 25, max_phrases: int = 50) -> list[str]:
    """Return shared shingles (as phrases) of length >= min_phr_len."""
    a_p = _prep(a)
    b_p = _prep(b)
    sa = set(make_shingles(a_p, k))
    sb = set(make_shingles(b_p, k))
    out = [p for p in sa & sb if len(p) >= min_phr_len]
    out.sort(key=len, reverse=True)
    return out[:max_phrases]

def similar_bullets(ba: list[str], bb: list[str], embedder, threshold: float = 0.85) -> List[Tuple[int,int,float]]:
    """
    Given two bullet lists (strings), return index pairs (i,j,score) with cosine >= threshold.
    """
    if not ba or not bb:
        return []
    # Preprocess bullets for embedding (keep original text for display)
    ba_p = [ _prep(x) for x in ba ]
    bb_p = [ _prep(x) for x in bb ]

    va = np.array(embedder.encode(ba_p))
    vb = np.array(embedder.encode(bb_p))
    vb_n = vb / (np.linalg.norm(vb, axis=1, keepdims=True) + 1e-8)

    out: List[Tuple[int,int,float]] = []
    for i, v in enumerate(va):
        vn = v / (np.linalg.norm(v) + 1e-8)
        sims = vb_n @ vn
        j = int(np.argmax(sims))
        s = float(sims[j])
        if s >= threshold:
            out.append((i, j, s))
    # Keep unique j with highest score
    seen = set()
    res: List[Tuple[int,int,float]] = []
    for i, j, s in sorted(out, key=lambda x: -x[2]):
        if j in seen:
            continue
        seen.add(j)
        res.append((i, j, s))
    return res

# -------------------- Highlighters -----------------------

def _merge_intervals(spans: Sequence[tuple[int,int]]) -> list[tuple[int,int]]:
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
    spans: list[tuple[int,int]] = []
    for p in phrases:
        p0 = _prep(p)
        if not p0:
            continue
        pl = p0.lower()
        for m in re.finditer(re.escape(pl), low):
            spans.append((m.start(), m.end()))
    return _merge_intervals(spans)

def _highlight_text(text: str, phrases: list[str]) -> str:
    """
    Wrap overlap phrases in <span class='overlap'>, everything else in 'nonoverlap'.
    Input is raw; we coerce & strip placeholders internally.
    """
    t = _prep(text)
    if not t:
        return ""
    spans = _find_phrase_spans(t, phrases)
    if not spans:
        return f"<span class='nonoverlap'>{html.escape(t)}</span>"

    out: list[str] = []
    last = 0
    for s, e in spans:
        if s > last:
            out.append(f"<span class='nonoverlap'>{html.escape(t[last:s])}</span>")
        out.append(f"<span class='overlap'>{html.escape(t[s:e])}</span>")
        last = e
    if last < len(t):
        out.append(f"<span class='nonoverlap'>{html.escape(t[last:])}</span>")
    return "".join(out)

def _tokenize_keep_tech(s: str) -> list[str]:
    """Keep programming-ish tokens like C#, C++, Node.js, AWS, etc."""
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9+\-#\.]{1,}", s)
    return toks

_STOP = {
    # light English stoplist
    "the","a","an","and","or","for","to","of","in","on","with","by","at","from","as","is","are",
    "was","were","be","been","this","that","these","those","it","its","their","our","your","i",
    "we","they","you","he","she","them","his","her","our","your","but","if","then","else",
}

def _shared_keywords(a: str, b: str, min_len: int = 3, top_k: int = 120) -> list[str]:
    a0 = _prep(a); b0 = _prep(b)
    ta = [t.lower() for t in _tokenize_keep_tech(a0)]
    tb = [t.lower() for t in _tokenize_keep_tech(b0)]
    ta = [t for t in ta if len(t) >= min_len and t not in _STOP]
    tb = [t for t in tb if len(t) >= min_len and t not in _STOP]
    # count and intersect
    ca: dict[str,int] = {}
    for t in ta: ca[t] = ca.get(t, 0) + 1
    cb: dict[str,int] = {}
    for t in tb: cb[t] = cb.get(t, 0) + 1
    common = set(ca) & set(cb)
    # score shared tokens by frequency and length
    scored = sorted(common, key=lambda t: (ca[t] + cb[t], len(t)), reverse=True)
    return scored[:top_k]

def _highlight_tokens(text: str, tokens: list[str]) -> str:
    t = _prep(text)
    if not t or not tokens:
        return f"<span class='nonoverlap'>{html.escape(t)}</span>"
    # sort longer first to avoid partial shadowing
    pats = sorted(set(_prep(x) for x in tokens if x), key=len, reverse=True)
    if not pats:
        return f"<span class='nonoverlap'>{html.escape(t)}</span>"
    rx = re.compile(r"(" + "|".join(re.escape(p) for p in pats) + r")", flags=re.IGNORECASE)
    parts: list[str] = []
    last = 0
    for m in rx.finditer(t):
        s, e = m.span()
        if s > last:
            parts.append(f"<span class='nonoverlap'>{html.escape(t[last:s])}</span>")
        parts.append(f"<span class='overlap'>{html.escape(t[s:e])}</span>")
        last = e
    if last < len(t):
        parts.append(f"<span class='nonoverlap'>{html.escape(t[last:])}</span>")
    return "".join(parts)

def _diff_inline(a_raw: Any, b_raw: Any) -> tuple[str, str]:
    """
    Soft inline highlighter for bullet pairs: highlight shared tokens (case-insensitive).
    Robust to non-string inputs; excludes PII placeholders.
    """
    a = _prep(a_raw)
    b = _prep(b_raw)

    def mark(s: str, keep: set[str]) -> str:
        if not s:
            return ""
        tokens = re.findall(r"\w+|\W", s, flags=re.UNICODE)
        parts: list[str] = []
        for t in tokens:
            low = t.lower()
            if t.strip() and re.match(r"^\w+$", t) and low in keep:
                parts.append(f"<span class='overlap'>{html.escape(t)}</span>")
            else:
                parts.append(f"<span class='nonoverlap'>{html.escape(t)}</span>")
        return "".join(parts)

    ta = set(w.lower() for w in re.findall(r"\w+", a))
    tb = set(w.lower() for w in re.findall(r"\w+", b))
    keep = ta & tb
    return mark(a, keep), mark(b, keep)

# -------------------- Report Builder --------------------

def _pick_bullets(doc: dict) -> list[str]:
    """Pick a bullet list from a doc dict."""
    bullets = doc.get("bullets") or {}
    return bullets.get("experience") or bullets.get("projects") or bullets.get("body") or []

def _render_bullet_rows(
    q_bullets: list[str],
    o_bullets: list[str],
    bullet_matches: Sequence[Tuple[Any, Any, float]]
) -> str:
    """
    Render rows. bullet_matches can be:
      - (qi, oi, score) where qi/oi are indices into q_bullets/o_bullets
      - (q_text, o_text, score) where q_text/o_text are strings
    """
    rows: list[str] = []
    for a, b, sim in bullet_matches:
        # If indices, look up; otherwise treat as raw text
        if isinstance(a, int) and isinstance(b, int):
            qa = q_bullets[a] if 0 <= a < len(q_bullets) else ""
            ob = o_bullets[b] if 0 <= b < len(o_bullets) else ""
        else:
            qa = a
            ob = b
        a_hi, b_hi = _diff_inline(qa, ob)
        rows.append(f"""
          <tr>
            <td class="mono">{a_hi}</td>
            <td class="mono">{b_hi}</td>
            <td class="score">{sim:.2f}</td>
          </tr>
        """)
    if not rows:
        return ""
    return f"""
    <div class="panel" style="margin-top:12px;">
      <h3>Similar Bullets</h3>
      <table class="tbl">
        <thead>
          <tr><th>Uploaded</th><th>Top Match</th><th>Sim</th></tr>
        </thead>
        <tbody>
          {''.join(rows)}
        </tbody>
      </table>
      <div class="hint">Bullets are inline-highlighted on shared tokens; Sim = cosine similarity.</div>
    </div>
    """

def build_html_report(
    qdoc: dict,
    best_doc: dict,
    scores: dict,
    bullet_matches: Sequence[Tuple[Any, Any, float]],  # supports indices or strings
    overlap_phrases: list[str],
) -> str:
    """
    Build a side-by-side HTML report:
      - Exact overlaps (or soft keyword overlaps) highlighted green
      - Differences dimmed
      - Similar bullet pairs inline-highlighted with cosine score
      - Press 'H' in the report to toggle highlighting on/off
    """
    q_text = _prep(qdoc.get("text", ""))
    o_text = _prep(best_doc.get("text", ""))

    # Prefer exact phrase highlighting; if sparse, fall back to shared keywords.
    if overlap_phrases and len(overlap_phrases) >= 3:
        q_hi = _highlight_text(q_text, overlap_phrases)
        o_hi = _highlight_text(o_text, overlap_phrases)
        explain_mode = "Exact phrase overlaps"
    else:
        soft_tokens = _shared_keywords(q_text, o_text, min_len=3, top_k=150)
        q_hi = _highlight_tokens(q_text, soft_tokens)
        o_hi = _highlight_tokens(o_text, soft_tokens)
        explain_mode = "Shared keyword overlaps"

    # Bullets (coerced & robust)
    q_bullets = [ _prep(x) for x in _pick_bullets(qdoc) ]
    o_bullets = [ _prep(x) for x in _pick_bullets(best_doc) ]
    bullets_html = _render_bullet_rows(q_bullets, o_bullets, bullet_matches)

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
      .callout { color: var(--muted); font-size: 12px; }
      /* toggle */
      .no-highlight .overlap { background: transparent; }
      .no-highlight .nonoverlap { color: inherit; }
    </style>
    """

    head = f"""
    <h1>Resume Similarity Report</h1>
    <div class="meta">
      <span class="badge">Overall <span class="kpi">{scores.get("overall", 0):.2f}%</span></span>
      <span class="badge">Lex <span class="kpi">{scores.get("lexical", 0):.2f}%</span></span>
      <span class="badge">Sem <span class="kpi">{scores.get("semantic", 0):.2f}%</span></span>
      <span class="badge">Mode: {html.escape(explain_mode)}</span>
      <span class="callout">Press <strong>H</strong> to toggle highlighting</span>
    </div>
    """

    # ----------------- Exact/Soft Overlaps section -----------------
    exact = f"""
    <div class="panel">
      <h3>Overlaps</h3>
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
      <div class="hint">Green = overlap; gray = unique text (PII placeholders ignored).</div>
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

    return f"<!doctype html><html><head><meta charset='utf-8'>{css}</head><body>{head}{exact}{bullets_html}{script}</body></html>"
