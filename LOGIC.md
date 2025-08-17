
# LOGIC.md

```markdown
# 🧠 Logic & Algorithms

This document explains exactly **how** the screener works: what we index, how we score, and how decisions are made.

## Overview

1. **Index time (CLI):** parse every resume → normalize → build 3 signals (hash, lexical, semantic) → persist.
2. **Query time (API):** parse upload → **exact-dup gate** → candidate search → per-candidate scoring → **decision** → (optional) evidence report.

---

## A. Parsing & Normalization

- **Parsing:** PDFs via pdfminer; DOCX via python-docx. We extract `text` and a simple `layout` dict (page/line/bullet hints).
- **PII masking:** `mask_pii_if_enabled(text)` (phones, emails, etc.) to reduce false positives and make **hashing consistent**.
- **Normalization:** lowercase, whitespace collapse, Unicode cleanup, sectionization/bullet extraction.

```python
# parsing/normalize.py
def normalize_and_split(text: str) -> dict:
    # lower, collapse whitespace, normalize dash/bullet variants, etc.
    # extract sections and bullets (experience, education, projects...)
    return {"text": normalized_text, "sections": sections, "bullets": bullets}
````

---

## B. Signals & Indexes

### 1) Exact-duplicate hash (O(1))

Aggressive normalization → SHA-1 → perfect equality check for “effectively the same” resume.

```python
import hashlib
def normalized_hash(t: str) -> str:
    s = " ".join(t.lower().split())
    return hashlib.sha1(s.encode("utf-8")).hexdigest()
```

We persist a **hash map**: `hash -> [doc_ids...]`.

### 2) Lexical fingerprint (MinHash + LSH)

* Build MinHash signatures over word 5-grams (or char 5-grams for more robustness).
* Insert into an LSH index to retrieve likely neighbors.
* Provides a fast **Jaccard** overlap estimate without comparing to every doc.

### 3) Semantic vector (embeddings)

* Encode **whole document** with a sentence-transformer (configurable).
* Similar docs → high **cosine** similarity.
* Stored as `sem.npy` + `sem_ids.json`; searched via ANN (or brute force for small corpora).

### 4) Layout vector (optional)

* A small numeric vector (e.g., section order, bullet density). If unused, set `w_lay = 0.0`.

---

## C. Persistence

We write to `data/index/`:

* `docs.jsonl` — `{id, filename, path, text, sections, bullets, layout}`
* `sem.npy` + `sem_ids.json` — semantic vectors & ids
* `lay.npy` + `lay_ids.json` — layout vectors & ids (if used)
* `hash_index.json` — `normalized_hash(text) -> [doc_ids...]`

On API startup, `IndexStore.load()` rebuilds the in-memory stores/indices. If `hash_index.json` is missing, it’s rebuilt from `docs.jsonl`.

---

## D. Query-time pipeline

### Step 0 — Parse & normalize

* Detect file type by **extension** (robust for `curl`).
* `parse_file(raw, ct)` → `text, layout`.
* Keep `raw_text` (unmasked) for a **secondary** hash check.
* Mask PII, then `qdoc = normalize_and_split(text)`.

### Step 1 — Exact-dup gate

```python
h_masked = normalized_hash(qdoc["text"])
h_raw    = normalized_hash(" ".join(raw_text.lower().split()))
exact_ids = store.text_hash_to_ids.get(h_masked, []) or store.text_hash_to_ids.get(h_raw, [])
if exact_ids:
    # return 100% + plagiarized_likely immediately
```

### Step 2 — Candidate generation

* Take the union of:

  * **Semantic** nearest neighbors (cosine)
  * **Lexical** neighbors via LSH (MinHash)
  * (Optional) **layout** neighbors
* Deduplicate → cap at `k` (default 20).

### Step 3 — Per-candidate scoring

For each candidate:

* `s_sem = cosine(emb(q), emb(doc))  ∈ [0,1]`
* `s_lex = Jaccard estimate (MinHash) ∈ [0,1]`
* `s_lay ∈ [0,1]` (or `0.0` if unused)
* `total = w_sem*s_sem + w_lex*s_lex + w_lay*s_lay` (defaults: `0.60/0.40/0.0`)

Sort by `total` (desc) → choose **top matches** (with filenames) for response and report.

### Step 4 — Near-dup fallback (single-signal high)

If **best** candidate is basically identical on one signal, classify as plagiarized even if fusion lags:

* `best_sem ≥ 0.985` **or** `best_lex ≥ 0.95` → **100% plagiarized**.

### Step 5 — Decision policy

Combine fused thresholds with component overrides:

* **plagiarized\_likely** if:

  * near-dup hard gate (above), **or**
  * `total ≥ 0.85`, **or**
  * component override (e.g., `sem ≥ 0.90 & lex ≥ 0.25`, or `sem ≥ 0.80 & lex ≥ 0.60`)
* **needs\_review** if:

  * `total ≥ 0.30`, **or**
  * `sem ≥ 0.70` **or** `lex ≥ 0.35`
* otherwise **unique**

---

## E. Evidence report (HTML)

For `/screen_with_report` we render:

* Header with Overall/Lex/Sem
* **Exact overlaps** (or **soft keyword overlaps** if exact is sparse)
* **Similar bullets** (cosine-matched pairs with inline highlights)
* Filenames for context
  Saved to `data/reports/<timestamp>.html` and linked from the API/UI.

---

## F. Performance & scaling

* Exact hash: O(1)
* Candidate gen: sublinear via ANN + LSH (or brute force for small corpora)
* Scoring: O(K) embeddings + MinHash comparisons
* Index build: linear in docs (embedding & MinHash dominate)

Tips:

* For very large corpora, use FAISS/ScaNN for ANN, shard indexes, and parallelize indexing.
* Consider char-5g MinHash to absorb punctuation/bullet changes.

---

## G. “Why is total lower than semantic?”

Fused score is a **weighted average**. If lexical/layout is \~0, it drags the total down even if semantic is high. Component overrides in the decision policy prevent “good semantic but low total” from being mislabeled as unique.

---

## H. (Optional) stronger detection: passage-level + cross-encoder re-ranker

* Chunk resumes (e.g., 140 tokens, stride 70).
* Retrieve top-k per chunk (semantic + lexical).
* Re-rank the top candidates per chunk with a **cross-encoder** (e.g., `cross-encoder/ms-marco-MiniLM-L-6-v2`).
* Compute **coverage %** = (plagiarized char count / total) + **max span** + **source count**.
* Decision by coverage (e.g., ≥ 40% → plagiarized\_likely; 15–40% → needs\_review).
* Render a heatmap in the report.

This mirrors what many academic tools do in spirit and reduces false alarms from generic sections.
```
