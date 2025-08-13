# 📄 Resume Screener – Plagiarism Detection (API + UI)

A **FastAPI** app to detect plagiarism in resumes using:

* **Exact duplicate hashing** (100% hits for true duplicates)
* **Lexical overlap** (MinHash + LSH, Jaccard)
* **Semantic similarity** (sentence embeddings)
* **HTML evidence reports** (overlap & similar bullets)
* A clean **drag-and-drop UI** for non-technical users

Runs locally or in Docker.

---

## ✨ Features

* **PDF / DOCX** support
* **PII masking** (optional & consistent across CLI/API)
* **Exact dupes** → instant 100% match
* **Near dupes** → semantic/lexical rules (e.g. sem≥0.98 or lex≥0.95)
* **Top matches with filenames** in responses
* **Evidence report** (HTML) per best match
* **Tunable thresholds** → realistic `unique / needs_review / plagiarized_likely`
* **Drag & drop UI** – Screen or add to corpus in your browser
* **Hot reload** in dev; **non-root** container in prod

---

## 🗂 Project Layout

```
.
├─ data/
│  ├─ corpus/        # put resumes here to index (PDF/DOCX)
│  ├─ index/         # generated index files (gitignored)
│  └─ reports/       # generated HTML evidence reports (gitignored)
├─ src/resumescreener/
│  ├─ app.py         # FastAPI app + endpoints + UI static mounts
│  ├─ cli.py         # CLI: python -m resumescreener.cli index ./data/corpus
│  ├─ index/         # MinHash/LSH, vector stores, persistence
│  ├─ parsing/       # extract, normalize_and_split, normalized_hash
│  ├─ models/        # embedding model loader
│  ├─ evidence.py    # overlap & bullet pairing, HTML report builder
│  └─ scorer.py      # score_resume & utilities
├─ ui/
│  ├─ index.html     # drag & drop UI (Screen / Add to Corpus)
│  ├─ app.css
│  └─ app.js
├─ requirements.txt
├─ Dockerfile
├─ docker-compose.yml
├─ docker-compose.dev.yml        # optional, for hot reload
├─ .gitignore
└─ README.md
```

---

## ⚙️ Requirements

* Python **3.10–3.12** (if running locally)
* Docker & Docker Compose (if running in containers)
* (Optional) internet to download the embedding model on first run (cached afterward)

---

## 🧪 Local (no Docker)

### 1) Create venv & install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2) Index your corpus

Put resumes in `data/corpus/`, then:

```bash
export PYTHONPATH=src
python -m resumescreener.cli index ./data/corpus
```

This:

* Extracts & **masks PII** (consistent with API)
* Normalizes text
* Saves exact-dup **hashes** (for 100% matches)
* Builds lexical (MinHash/LSH) & semantic vector indexes
* Persists under `data/index/`

### 3) Run the API

```bash
export PYTHONPATH=src
uvicorn resumescreener.app:app --host 0.0.0.0 --port 8000 --reload
```

Open the UI at: **[http://localhost:8000/](http://localhost:8000/)**
API docs: **[http://localhost:8000/docs](http://localhost:8000/docs)**

---

## 🐳 Docker

### 1) Build & run (prod)

```bash
docker compose up --build
```

* App at **[http://localhost:8000/](http://localhost:8000/)**
* Reports at `/reports/<file>.html`

### 2) Dev mode (hot reload)

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build
```

### 3) Index in the running container

```bash
docker exec -it resume-screener \
  python -m resumescreener.cli index ./data/corpus
```

> Both compose files mount:
>
> * `./data` → `/app/data` (indexes, reports persist)
> * `./ui` → `/app/ui` (the static UI)
> * `./model-cache` → `/app/.cache/huggingface` (no re-downloads)

---

## 🖥 UI (Drag & Drop)

The UI is a static site served by FastAPI.

**Two tabs:**

* **Screen Resume**
  Drop a PDF/DOCX, toggle “Generate evidence report” (uses `/screen_with_report`), see **overall/lex/sem** and **Top Matches (with filenames)**. If a report is generated, click **Open Evidence Report**.
* **Add to Corpus**
  Drop a PDF/DOCX to add to the index (calls `/index` with the file’s original name).

> If you prefer the UI at `/ui`, update `ui/index.html` to load `/ui/app.css` & `/ui/app.js` and mount in `app.py` accordingly.
> Current setup serves the UI at the **site root** (`/`), so `/app.css` and `/app.js` just work.

---

## 🔌 API Endpoints

* `POST /screen`
  Returns similarity & decision (`unique / needs_review / plagiarized_likely`) + **top\_matches with filenames**.
* `POST /screen_with_report`
  Same as `/screen` + generates HTML report under `data/reports/`.
* `POST /index`
  Index a single uploaded resume (saves filename).
* `POST /persist`
  Persist in-memory stores to disk.
* `POST /reload_index`
  Reload from disk (useful after running the CLI without restarting the server).
* `GET /stats`
  Counts: `docs_indexed`, `sem_vectors`, `lay_vectors`, **`hashes`**.
* `GET /health`
  Ping endpoint for health checks.

### Example requests

**Screen via curl (DOCX/PDF by extension):**

```bash
curl -F 'file=@"/path/to/Resume.docx"' http://localhost:8000/screen
```

**With evidence report:**

```bash
curl -F 'file=@"/path/to/Resume.pdf"' http://localhost:8000/screen_with_report
```

**Index one resume via API:**

```bash
curl -F 'file=@"/path/to/Resume.pdf"' http://localhost:8000/index
```

> We accept by **file extension**, so `curl` doesn’t have to send MIME types. If you still want MIME:
> `;type=application/pdf` or `;type=application/vnd.openxmlformats-officedocument.wordprocessingml.document`.

---

## 🧠 How Detection Works (Quick)

1. **Exact-dup gate**
   Hash of normalized text (`normalized_hash`) vs. `hash_index.json`.
   If a hit → **100%**, `plagiarized_likely`.
2. **Candidate search**
   Mix of semantic nearest neighbors + lexical LSH neighbors.
3. **Scoring per candidate**

   * **semantic** = cosine(embedding\_q, embedding\_doc)
   * **lexical** = MinHash Jaccard estimate
   * **layout** (optional; often 0)
   * **fused** = `0.55*sem + 0.30*lex + 0.15*lay`
4. **Near-dup fallback**
   If `sem ≥ 0.98` **or** `lex ≥ 0.95`, treat as **100% plagiarized**.
5. **Decision policy**

   * ≥ 0.85 → **plagiarized\_likely**
   * 0.50–0.85 → **needs\_review**
   * < 0.50 → **unique**
     (Plus component overrides so high semantic alone can prompt **needs\_review**.)

**Reports** show long exact overlaps, similar bullets with cosine scores, and link directly from the UI.

---

## 🔧 Configuration & Tuning

* **Weights** (`config.py`):
  If you’re not using layout, set `w_lay = 0.0` and redistribute (e.g., `w_sem=0.60`, `w_lex=0.40`).
* **MinHash** (`index/minhash_store.py`):
  Keep `NUM_PERM` consistent (e.g., 256) for both MinHash and LSH.
  Word-5g is default; **char-5g** can improve robustness to punctuation/bullets.
* **Thresholds** (`app.py` → `decide_label`):
  Adjust **plagiarized/review** and near-dup gates to tune sensitivity.
* **PII masking**:
  The CLI and API both mask before normalization to keep hashes consistent.

---

## 🛠 Maintenance

* **Reindex** after changing shingling, NUM\_PERM, masking, or weights:

  ```bash
  rm -rf ./data/index
  export PYTHONPATH=src
  python -m resumescreener.cli index ./data/corpus
  ```

  Then reload in API:

  ```bash
  curl -X POST http://localhost:8000/reload_index
  ```

* **Health**:

  * `GET /health` → 200 if up
  * `GET /stats` → check counts (`hashes` > 0 means hash map loaded)

---

## 🧩 Troubleshooting

* **“Please upload a PDF or DOCX.”**
  We accept by extension; ensure file ends with `.pdf` or `.docx`.
* **Exact duplicates show \~70%**
  The hash gate didn’t fire. Make sure:

  * CLI & API both mask PII the same way
  * You reindexed, then called `/reload_index` (or restarted the API)
  * `GET /stats` shows `hashes > 0`
* **UI buttons don’t work**
  Ensure UI is served at root and JS/CSS load:
  `/app.css`, `/app.js` should return 200 (no 404s).
* **“Expecting minhash length 128, got 256”**
  Your LSH and MinHash `num_perm` must match. Pick **256** everywhere and reindex.

---

## 🔒 Privacy & Security

* Everything runs locally; no data leaves your machine/container.
* PII masking can be enabled to strip names/emails/phones before indexing & hashing.
* Reports are static HTML saved under `data/reports/`.

---

## 📜 License

MIT (or your chosen license).

---

## 🙋‍♂️ FAQ

**Q:** Can I screen without generating a report?
**A:** Yes — use `/screen` from the UI or API.

**Q:** Can I add resumes to the corpus from the UI?
**A:** Yes — “Add to Corpus” tab uploads to `/index`.

**Q:** Can I bulk index from the UI?
**A:** Not yet — for bulk use the CLI (`python -m resumescreener.cli index ./data/corpus`). A bulk UI can be added later.

**Q:** Will it catch paraphrased plagiarism?
**A:** Often, via semantic similarity and bullet pairing. For deeper coverage, add passage-level chunking + cross-encoder re-rankers (planned).
