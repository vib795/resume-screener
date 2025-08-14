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
├─ docker-compose.dev.yml
├─ .gitignore
└─ README.md
```

---

## ⚙️ Requirements

* Python **3.10–3.12** (local run)
* Docker & Docker Compose
* Internet (first model download only; cached afterward)

---

## 🧪 Local Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Index corpus:

```bash
export PYTHONPATH=src
python -m resumescreener.cli index ./data/corpus
```

Run API:

```bash
uvicorn resumescreener.app:app --host 0.0.0.0 --port 8000 --reload
```

---

## 🐳 Docker

Prod:

```bash
docker compose up --build
```

Dev (hot reload):

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build
```

Index inside container:

```bash
docker exec -it resume-screener python -m resumescreener.cli index ./data/corpus
```

---

## 🖥 UI

Two tabs:

* **Screen Resume** → drop file, optional HTML report
* **Add to Corpus** → drop file to index

---

## 🔌 API Endpoints

* `/screen` → returns scores + decision
* `/screen_with_report` → returns scores + saves HTML evidence
* `/index` → adds single resume to index
* `/reload_index` → reloads from disk
* `/stats` → index stats
* `/health` → health check

---

## 🧠 How Detection Works

1. Exact dup hash check
2. Candidate search (semantic + lexical)
3. Score each candidate
4. Apply thresholds to label:

   * ≥ 0.85 → `plagiarized_likely`
   * 0.30–0.85 → `needs_review`
   * < 0.30 → `unique`

---

## 🔁 Switching Embedding Models (No Code Change)

### Local

```bash
rm -rf ./data/index
export RESUME_SCREENER_EMBEDDER_MODEL="sentence-transformers/all-mpnet-base-v2"
export RESUME_SCREENER_PII_MASKING=1
export PYTHONPATH=src
python -m resumescreener.cli index ./data/corpus
uvicorn resumescreener.app:app --reload
```

### Docker

Edit `docker-compose.yml`:

```yaml
environment:
  RESUME_SCREENER_EMBEDDER_MODEL: "sentence-transformers/all-mpnet-base-v2"
```

Rebuild:

```bash
docker compose up --build -d
```

### Optional `.env`

```
RESUME_SCREENER_EMBEDDER_MODEL=sentence-transformers/all-mpnet-base-v2
```

And in compose:

```yaml
env_file:
  - ./.env
```

---

## 📏 Model Compatibility Table

| Model                                         | Dim | Speed  | Accuracy | Multilingual | Reindex Needed?           |
| --------------------------------------------- | --- | ------ | -------- | ------------ | ------------------------- |
| all-MiniLM-L6-v2                              | 384 | Fast   | Good     | No           | Only if switching to ≠384 |
| all-MiniLM-L12-v2                             | 384 | Medium | Better   | No           | No if target also 384     |
| paraphrase-MiniLM-L6-v2                       | 384 | Fast   | Good     | No           | No if target also 384     |
| paraphrase-multilingual-MiniLM-L12-v2         | 384 | Medium | Good     | Yes          | No if target also 384     |
| all-mpnet-base-v2                             | 768 | Medium | High     | No           | Yes if current dim ≠ 768  |
| paraphrase-mpnet-base-v2                      | 768 | Medium | High     | No           | Yes if current dim ≠ 768  |
| distiluse-base-multilingual-cased-v2          | 512 | Medium | Good     | Yes          | Yes if current dim ≠ 512  |
| xlm-r-100langs-bert-base-nli-stsb-mean-tokens | 768 | Slow   | Good     | Yes          | Yes if current dim ≠ 768  |

**Rule:**
Same dim → no reindex needed.
Different dim → reindex required:

```bash
rm -rf ./data/index
python -m resumescreener.cli index ./data/corpus
```

---

## 🧪 Quick Check After Switching

1. Set `RESUME_SCREENER_EMBEDDER_MODEL`
2. Restart app
3. `GET /stats` → non-zero counts
4. If FAISS dim mismatch error → reindex as above
