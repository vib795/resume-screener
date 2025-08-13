## 🧠 Logic & Algorithms

This section documents exactly **how** the screener works: what we index, how we score, and how decisions are made.

### Overview

1. **Index time (CLI):** parse every resume → normalize → build 3 signals (hash, lexical, semantic) → persist.
2. **Query time (API):** parse upload → **exact-dup gate** → candidate search → per-candidate scoring → **decision** → (optional) evidence report.

---

### A. Parsing & Normalization

* **Parsing:** PDFs via `pdfminer.six`; DOCX via `python-docx`. We extract `text` and a simple `layout` dict (page/line/bullet hints).
* **PII masking:** `mask_pii_if_enabled(text)` (phones, emails, etc.) to reduce false positives and ensure **consistent hashing**.
* **Normalization:** lowercase, whitespace collapse, Unicode cleanup, sectionization/bullet extraction.

```python
# parsing/normalize.py
def normalize_and_split(text: str) -> dict:
    # lower, collapse whitespace, normalize dash/bullet variants, etc.
    # extract sections and bullets (experience, education, projects...)
    return {"text": normalized_text, "sections": sections, "bullets": bullets}
```

---

### B. Signals & Indexes (what we store)

#### 1) Exact-duplicate hash

Aggressive normalization + SHA-1 → perfect equality check for “effectively the same” resume.

```python
# parsing/normalize.py
import hashlib
def normalized_hash(t: str) -> str:
    s = " ".join(t.lower().split())      # lowercase + collapse whitespace
    return hashlib.sha1(s.encode("utf-8")).hexdigest()
```

We persist a **hash map**: `hash -> [doc_ids...]` to catch 100% duplicates in O(1).

#### 2) Lexical fingerprint (MinHash + LSH)

We represent each doc with a **MinHash** signature over n-gram shingles and insert it into a **Locality Sensitive Hashing** (LSH) index. This approximates **Jaccard** overlap without comparing to every document.

```python
# index/minhash_store.py
NUM_PERM = 256   # must match LSH num_perm
K = 5            # word-5g; (consider char-5g for more robustness)

def shingles(text: str, k: int = K) -> list[str]:
    words = re.findall(r"\w+", text.lower())
    return [" ".join(words[i:i+k]) for i in range(max(0, len(words)-k+1))]

def build_minhash(text: str) -> MinHash:
    mh = MinHash(num_perm=NUM_PERM)
    for sh in shingles(text):
        mh.update(sh.encode("utf8"))
    return mh

class MinhashStore:
    def __init__(self, threshold=0.3):
        self.lsh = MinHashLSH(threshold=threshold, num_perm=NUM_PERM)
        self.store = {}  # doc_id -> MinHash

    def add(self, doc_id, text):
        mh = build_minhash(text)
        self.store[doc_id] = mh
        self.lsh.insert(doc_id, mh)

    def jaccard(self, a_id, b_text) -> float:
        a = self.store.get(a_id); b = build_minhash(b_text)
        return a.jaccard(b)
```

**Why MinHash?**
It estimates Jaccard quickly; LSH lets us **retrieve likely neighbors** in sublinear time.

#### 3) Semantic vector (embeddings)

We embed the **whole document** (you can later do per-passage) with a sentence-transformer. Similar docs → high cosine similarity.

```python
# models/embedder.py (conceptual)
v_doc = embedder.encode([doc_text])[0]  # np.ndarray float32
# stored in a matrix with parallel id list, searched by cosine similarity
```

#### 4) Layout vector (optional)

A small numeric vector (e.g., bullet density, section order). If you don’t actively use it yet, set `w_lay = 0.0` in config so it doesn’t cap your fused score.

---

### C. Persistence

We write to `data/index/`:

* `docs.jsonl` — one JSON per doc: `{id, filename, path, text, sections, bullets, layout}`
* `sem.npy` + `sem_ids.json` — semantic vectors & their doc ids
* `lay.npy` + `lay_ids.json` — layout vectors & their ids (if used)
* `hash_index.json` — `normalized_hash(text) -> [doc_ids...]`

On API startup (`IndexStore.load()`), we rebuild the in-memory stores/indices. If `hash_index.json` is missing (older index), we rebuild the hash map from `docs.jsonl`.

---

### D. Query-time pipeline

#### Step 0 — Parse & normalize

* Determine file type by **extension** (robust for `curl`).
* `parse_file(raw, ct)` → `text, layout`.
* Keep `raw_text` (unmasked) for a secondary hash check.
* Mask PII, then `qdoc = normalize_and_split(text)`.

#### Step 1 — **Exact-dup gate (O(1))**

```python
h_masked = normalized_hash(qdoc["text"])
h_raw    = normalized_hash(" ".join(raw_text.lower().split()))
exact_ids = store.text_hash_to_ids.get(h_masked, []) or store.text_hash_to_ids.get(h_raw, [])
if exact_ids:
    # return 100% + plagiarized_likely immediately
```

If a normalized (or raw) hash matches, we **short-circuit** → 100% plagiarized with filenames.

#### Step 2 — Candidate generation

We get a small set of likely matches using both semantics and lexicon:

```python
cids = store.candidates(qdoc, layout, k=20)
# Typical strategy:
# - top-K semantic nearest neighbors by cosine
# - union with LSH neighbors via MinHash query
# - (optional) layout neighbors
# - deduplicate and cap at k
```

This reduces N→K so we score precisely only a few docs.

#### Step 3 — Per-candidate scoring

For each candidate `cid`:

```python
# semantic
v_q = embedder.encode([qdoc["text"]])[0]
v_o = embedder.encode([odoc["text"]])[0]
s_sem = cosine(v_q, v_o)  # 0..1

# lexical (Jaccard est. via MinHash)
s_lex = jaccard_over_text(qdoc["text"], odoc["text"])  # 0..1

# layout (0..1) or 0.0 if unused
s_lay = 0.0

# fused total
w_sem, w_lex, w_lay = 0.55, 0.30, 0.15  # tune in config
total = w_sem*s_sem + w_lex*s_lex + w_lay*s_lay
```

We sort candidates by **total** descending and keep the top matches (with filenames) for the response.

> **Tip:** If layout isn’t used yet, set `w_lay = 0.0` so strong lex/sem can reach higher totals.

#### Step 4 — Near-duplicate fallback (single-signal high)

If the **best** candidate is basically identical on one signal, treat it as plagiarized even if fusion lags:

```python
if best_sem >= 0.98 or best_lex >= 0.95:
    # Return 100% + plagiarized_likely with that doc
```

Examples where this triggers: re-exported PDF/DOCX, trivial edits, punctuation differences.

#### Step 5 — Decision policy

We compute a decision label from **both** fused and component scores. This prevents “sem=0.75 but total=0.41” from being misclassified as unique.

```python
def decide_label(best_total: float, best_lex: float, best_sem: float) -> str:
    # 1) near-dup hard gates
    if best_sem >= 0.98 or best_lex >= 0.95:
        return "plagiarized_likely"

    # 2) fused thresholds
    PLAGIARIZED_FUSED = 0.85
    REVIEW_FUSED      = 0.50

    # 3) component overrides (catch single-strong-signal cases)
    if (best_sem >= 0.90 and best_lex >= 0.25) or (best_sem >= 0.80 and best_lex >= 0.60):
        return "plagiarized_likely"
    if best_sem >= 0.70 or best_lex >= 0.35:
        return "needs_review"

    # 4) fallback to fused
    if best_total >= PLAGIARIZED_FUSED:
        return "plagiarized_likely"
    if best_total >= REVIEW_FUSED:
        return "needs_review"

    return "unique"
```

**Interpretation (default):**

* **plagiarized\_likely**: exact dup, near-dup, or very high fused
* **needs\_review**: moderate fused (≥0.50) or strong single signal (e.g., sem≥0.70)
* **unique**: below those thresholds

You can make it stricter/looser by changing these constants.

---

### E. Evidence report (HTML)

For `/screen_with_report`, we produce an HTML file showing:

* **Header card** with overall/lex/sem scores
* **Exact overlap phrases** (long multi-word matches highlighted in both docs)
* **Similar bullets** (aligned by embedding cosine, threshold \~0.85)
* **Source metadata** (filenames)

Saved to `data/reports/<timestamp>.html`, served at `/reports/...`. The UI links directly to it.

---

### F. Complexity & performance notes

* **Exact hash check:** O(1)
* **Candidate gen:** O(log N) amortized via ANN & LSH (or O(N) if brute force)
* **Per-candidate scoring:** O(K) vector ops + MinHash comparisons (fast)
* **Index build:** Linear in docs; MinHash + embedding per doc dominate

Scaling tips:

* Use **FAISS** or similar for semantic ANN (currently brute force works to tens of thousands).
* Consider **char-5g** MinHash to capture punctuation/bullet changes without lowering K too much.
* For very large corpora, shard indexes (by first letter of hash, etc.) and parallelize indexing.

---

### G. Why scores sometimes “look low”

The fused score is a **weighted average**. If either lexical or layout is \~0, it drags down the total even with a decent semantic score.

* Example: `sem=0.75`, `lex=0.0`, `lay=0.0`, `w=(0.55,0.30,0.15)` → total `0.4125`.
* Fixes: **(1)** set `w_lay=0` if unused; **(2)** use the **component overrides** in `decide_label` so high semantic alone can trigger `needs_review`.

---

### H. Future: passage-level coverage (optional extension)

To mirror university tools:

* **Chunk** resumes (e.g., 140 tokens, stride 70)
* Retrieve top-k **per chunk** (semantic + lexical), apply thresholds
* Compute **coverage %** (plagiarized chars / total), **max span**, and **source count**
* Decide based on coverage (e.g., ≥40% → plagiarized\_likely; 15–40% → review)
* Render a **heatmap** in the report

This reduces false alarms from generic sections and pinpoints where plagiarism occurs.

---

### I. End-to-end pseudocode

```python
# Index
for file in corpus:
    text, layout = parse(file)
    text = mask_pii_if_enabled(text)
    doc  = normalize_and_split(text)
    doc["filename"] = file.name
    h = normalized_hash(doc["text"])

    store.docs[doc_id] = doc
    store.text_hash_to_ids.setdefault(h, []).append(doc_id)
    store.lex.add(doc_id, doc["text"])
    store.sem.add(doc_id, embedder.encode([doc["text"]])[0])
    store.lay.add(doc_id, layout_features(layout))
store.persist()

# Screen
text, layout = parse(upload)
raw_text = text
text = mask_pii_if_enabled(text)
qdoc = normalize_and_split(text)

# exact dup?
if hash(qdoc["text"]) in hash_index or hash(raw_text) in hash_index:
    return 100%, plagiarized_likely

# candidates
cids = store.candidates(qdoc, layout, k=20)

# score
v_q = embedder.encode([qdoc["text"]])[0]
scored = []
for cid in cids:
    odoc = store.get(cid)
    s_lex = jaccard_over_text(qdoc["text"], odoc["text"])
    s_sem = cosine(v_q, embedder.encode([odoc["text"]])[0])
    total = 0.55*s_sem + 0.30*s_lex + 0.15*0.0
    scored.append((cid, total, s_lex, s_sem))
best = max(scored, key=lambda x: x[1])
if best.s_sem >= 0.98 or best.s_lex >= 0.95:
    return 100%, plagiarized_likely
decision = decide_label(best.total, best.s_lex, best.s_sem)
return round(best.total*100,2), decision, top_matches, optional_report
```
