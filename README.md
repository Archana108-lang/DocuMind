# DocuMind AI
### Enterprise Retrieval-Augmented Document Intelligence and Knowledge Retrieval System

**Project 5 | Expert-level academic portfolio project | Local-first RAG**

DocuMind upgrades the original Ask My PDF Bot from a single-PDF, OpenRouter-based LangChain chatbot to a persistent local document workspace. It retrieves evidence across PDF and Word files, maintains conversation history, and displays citations alongside answers. No AWS account, API key or paid service is required.

## Architecture

```text
PDF / DOCX -> extraction + optional OCR -> 1000-character chunks (200 overlap)
          -> local Sentence Transformer embeddings -> SQLite + FAISS
Question  -> conversational expansion -> BM25 + semantic retrieval (RRF)
          -> optional local CrossEncoder -> evidence gating
          -> Ollama / exact-excerpt answer -> citations + SQLite conversation
          -> FastAPI -> Streamlit dashboard
                         Prometheus -> Grafana
```

## Features and implementation

| Feature | Implementation |
|---|---|
| Multiple documents | Batch PDF and DOCX ingestion; SHA-256 duplicate detection |
| Large PDF | Page-wise extraction, 200 MB per-file default (configurable), no fixed page cap |
| Word | DOCX paragraph/table extraction; legacy .doc not supported |
| OCR | Tesseract through PyMuPDF on pages with little text |
| Citations | Original filename and PDF page; DOCX body block number (not a fabricated page) |
| Embeddings | all-MiniLM-L6-v2 locally; explicit lightweight hashing backend |
| Vector search | FAISS exact normalized inner product; cached in memory and rebuilt from SQLite |
| Hybrid | BM25 lexical + dense search, reciprocal-rank fusion |
| Reranking | Optional MS MARCO MiniLM CrossEncoder, degraded mode labelled if unavailable |
| Generation | Ollama strict evidence selection or citation-linked synthesis; extractive fallback |
| Memory | Previous successful question used for follow-up retrieval; conversation ID isolates history |
| Management | persistent SQLite documents, chunks, embeddings, history; delete document/turn/conversation |
| Dashboard | Assistant, Documents, History, Performance, About |
| Monitoring | Prometheus counters/gauges/histogram and pre-provisioned Grafana dashboard |
| Evaluation | Synthetic retrieval/answer/refusal benchmark and automated tests |

### Answer modes

- **Strict (default):** Ollama selects exact evidence excerpts by ID; displayed answers contain only excerpts from the source. If Ollama is unavailable or outputs malformed JSON, an extractive evidence fallback appears with a warning. A valid empty selection causes refusal.
- **Extractive:** no LLM required; ranks and quotes retrieved excerpts. Evidence can be relevant but may not fully answer a question.
- **Synthesis:** Ollama generates concise claims, with cited evidence IDs validated structurally. Semantic correctness is not guaranteed. Verify all claims against the displayed original excerpts.

The system applies conservative similarity/lexical checks and refuses unsupported queries. These are heuristics, not a guarantee of no hallucinations or reliable rejection of every out-of-scope query. No real legal files are included. This is a single-user research prototype, not an authenticated multi-tenant legal deployment.

## Windows + VS Code setup

Recommended: **64-bit Python 3.11** (Python 3.12 used for smoke tests). For CPU laptops, 8 GB RAM is a practical minimum for the lightweight path; 16 GB is preferable for local LLM/reranking. Model downloads require internet once and several GB of available disk. Mistral 7B generally needs more memory than TinyLlama; start with TinyLlama.

### 1. Extract ZIP and open folder

Extract the ZIP, open the `DocuMind-AI` folder in VS Code, and open Terminal > New Terminal. Use PowerShell.

```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If activation fails, use `.\.venv\Scripts\python.exe` in place of `python`. Do not paste the PowerShell prompt itself.

### 2. Download the local models (one time)

```powershell
python scripts/download_models.py
```

This downloads the embedding model and optional cross-encoder to your Hugging Face cache. The API defaults to offline mode; the download script deliberately enables network access for initial setup. Keep the same Windows user/cache directory thereafter. For a lightweight installation, set `$env:RERANK="false"` before the download and keep it disabled when running the API.

### 3. Install Ollama and optional OCR

Install Ollama from its official download page (https://ollama.com/download). Ensure the local Ollama app/server is running, then execute:

```powershell
ollama pull tinyllama
ollama list
```

For a larger model, use `ollama pull mistral`, then set `$env:OLLAMA_MODEL="mistral"` before starting the API. If Ollama is unavailable, select Evidence only in the dashboard.

For OCR install Tesseract 5 and its English language data. Set the path to your own tessdata installation, for example:

```powershell
$env:TESSDATA_PREFIX="C:\Program Files\Tesseract-OCR\tessdata"
```

If scanning is not required, set `$env:OCR_ENABLED="false"`. The pipeline reports skipped/unreadable pages. A completely unreadable file is rejected.

### 4. Start FastAPI (Terminal 1)

```powershell
.\.venv\Scripts\Activate.ps1
$env:OFFLINE_MODE="true"
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs for interactive API documentation. Do not use multiple Uvicorn workers: the in-memory index cache is designed for one API process.

### 5. Start Streamlit (Terminal 2)

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run streamlit_app.py
```

Open http://localhost:8501. Keep both terminals running. Use **Documents > Upload > Index documents**, then **Assistant**. Choose a conversation ID and answer mode. Select a subset of documents or leave scope blank to search all. Click citations to inspect original passages. For cross-document analysis, select the documents and ask a focused comparative question; retrieval is top-k, not exhaustive whole-document review.

### Lightweight mode

If model installation is not possible, use explicit hash embeddings (lexical baseline, not semantic Transformer quality). Use a separate data directory since embeddings from different models cannot mix.

```powershell
$env:DocuMind_DATA="data-light"
$env:EMBEDDING_BACKEND="hash"
$env:RERANK="false"
$env:ANSWER_MODE="extractive"
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Start Streamlit as above and select Evidence only. Hash mode is also used in automated tests.

## Configuration

Set environment variables in the API terminal **before** starting the server. Stop/restart after changes.

| Variable | Default |
|---|---|
| DocuMind_DATA | data |
| EMBEDDING_BACKEND | sentence_transformers |
| EMBEDDING_MODEL | sentence-transformers/all-MiniLM-L6-v2 |
| RERANK | true |
| RERANKER_MODEL | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| OFFLINE_MODE | true |
| OLLAMA_URL | http://127.0.0.1:11434 |
| OLLAMA_MODEL | tinyllama |
| OLLAMA_TIMEOUT | 25 seconds |
| ANSWER_MODE | strict |
| MIN_SIMILARITY | 0.42 (cosine heuristic; tune with real labels) |
| OCR_ENABLED | true |
| OCR_LANGUAGE | eng |
| MAX_UPLOAD_MB | 200 |
| DocuMind_API | http://127.0.0.1:8000 (dashboard terminal) |

The Streamlit upload limit is separately configured in `.streamlit/config.toml`. Never allow public access to the API without authentication and authorization. File content, chunks, vectors and questions are stored locally in SQLite under DocuMind_DATA. Deleting a document removes raw bytes/chunks and history turns citing it; database/WAL free space or backups may retain deleted bytes. Use disk encryption and an appropriate secure-removal/backup policy for confidential information.

## API

| Method | Route | Description |
|---|---|---|
| GET | /health | Service/config status (not model readiness) |
| GET | /documents | List indexed documents |
| POST | /documents | Upload multipart files (field files) |
| DELETE | /documents/{id} | Delete file and chunks, invalidate index |
| POST | /ask | Ask question with session, mode, document_ids |
| GET | /history?session=default | Recent conversation turns |
| DELETE | /history/{id}?session=default | Delete one turn |
| DELETE | /history?session=default | Clear conversation |
| GET | /metrics | Prometheus metrics |

Example request JSON:
```json
{"question":"What is the renewal period?","session":"research","mode":"strict","document_ids":null}
```

## Docker and monitoring (optional)

Install Docker Desktop and enable its Linux container engine. From project root:

```powershell
docker compose build
docker compose up -d ollama
docker compose exec ollama ollama pull tinyllama
docker compose run --rm api python scripts/download_models.py
docker compose up -d
docker compose ps
```

- Streamlit: http://localhost:8501
- API docs: http://localhost:8000/docs
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 — username `admin`, initial password `DocuMind-local-change-me` (change it; set GRAFANA_PASSWORD before first creation).
- Grafana dashboard: **DocuMind AI | Local Retrieval**. Ask questions to populate metrics. Five-minute P95 latency series needs enough requests/scrapes.

```powershell
docker compose down
```

Named volumes retain local data and models; do **not** add `-v` unless intentionally deleting them. Initial Docker builds/model downloads need internet; running cached services need no paid provider.

## Testing and benchmarking

```powershell
python -m pytest -q
python benchmark.py --backend hash --mode extractive
python benchmark.py --backend sentence_transformers --rerank --mode strict
```

Benchmark runs in a temporary database and writes JSON results. It measures retrieval hit@6, exact answer-and-citation match on synthetic labelled passages, out-of-scope refusal rate, and end-to-end latency. It does not measure performance on your law firm's documents. The included test suite covers PDF, 104-page PDF, scanned PDF OCR (when Tesseract installed), DOCX, citations, scope, follow-ups, persistence, document/history deletion, API and mocked Ollama JSON responses.

See `tests/test_results.txt` and `tests/synthetic_benchmark.json` for executed results.

| Requirement | Target | Status |
|---|---|---|
| Answer latency | <5 seconds | Benchmark includes lightweight extractive mode; actual LLM performance depends on hardware/model |
| Retrieval accuracy | >90% | Tiny synthetic hit@6 measured; needs representative labelled corpus validation |
| Hallucination | Zero OOS | Heuristic screening + abstention; no universal guarantee |
| Source page | Every answer | PDF exact page / Word body block, with excerpts |
| Scale | 500,000 pages | Architecture is prototype; 104-page PDF tested, not 500k-page load tested |

Production scale would require persistent ANN indexing, paginated/async ingestion, access-control policies, tenant isolation, storage encryption, audit controls, operational backups, human review and representative evaluation. Current exact FAISS index and BM25 are in-memory and rebuild on changes. Large document ingestion is synchronous; RAM/CPU and upload limits matter. OCR may misread scans. The code does not render DOCX pages or handle images embedded in DOCX.

## Troubleshooting

- **Connection refused 8000:** start the FastAPI terminal first. Confirm /docs opens.
- **Missing local model files:** run `python scripts/download_models.py` online once.
- **Ollama connection failed:** start Ollama, check `ollama list`, or use extractive mode.
- **Embedding model mismatch:** use a new DocuMind_DATA directory or remove/reindex documents; do not combine incompatible vectors.
- **OCR unavailable:** install Tesseract language data and configure TESSDATA_PREFIX.
- **Slow laptop:** disable reranking, use TinyLlama/extractive mode, and limit scope.
- **Port already used:** set a different Uvicorn port and update DocuMind_API in the dashboard terminal.

## Project structure

```
DocuMind-AI/
  api.py, app.py                 FastAPI entry points
  streamlit_app.py              Dashboard
  DocuMind/
    config.py                   Settings
    ingest.py                   PDF / DOCX / OCR / chunking
    retrieval.py                Embedding / FAISS / BM25
    store.py                    SQLite persistence
    engine.py                   RAG and grounded answer pipeline
  scripts/download_models.py    One-time Hugging Face cache
  tests/                        Test code and executed reports
  benchmark.py                  Synthetic benchmark
  monitoring/                   Prometheus and Grafana configurations
  Dockerfile, docker-compose.yml
  requirements.txt, .gitignore, README.md
```

### Upgrade notes

The original app's FAISS similarity search, PDF ingestion and 1000/200 chunking settings are retained in the new architecture. The old `load_qa_chain`, `OpenAIEmbeddings` and OpenRouter API dependency were replaced with custom Python and local models to avoid legacy LangChain imports and cloud billing. The original ZIP is unchanged.
