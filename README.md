# DocuMind AI
### Enterprise Retrieval-Augmented Document Intelligence Assistant

**Retrieve knowledge · Understand documents · Generate evidence-based answers**

![Python](https://img.shields.io/badge/Python-3.11-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-API-009688) ![Cohere](https://img.shields.io/badge/Cohere-LLM-purple) ![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-orange) ![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red) ![SQLite](https://img.shields.io/badge/SQLite-Database-blue) ![Docker](https://img.shields.io/badge/Docker-Optional-2496ED)

[Overview](#01--project-overview) · [Features](#02--core-features) · [Screenshots](#03--application-screenshots) · [Setup](#07--getting-started) · [Models](#10--models-and-document-data) · [Explainability](#11--explainability-and-citations)

> **Prototype notice:** DocuMind is an academic RAG prototype. Generated answers require source verification. Document processing and storage are local, but Cohere generation sends selected document excerpts and questions to an external API. Do not upload confidential material without authorization.

## 01 · Project overview

DocuMind AI is a retrieval-augmented generation (RAG) system designed to help users search, understand and analyze unstructured documents using natural-language questions. It combines local semantic embeddings, FAISS vector search, BM25 keyword retrieval, optional cross-encoder reranking and Cohere language-model generation.

Enterprise teams often spend substantial time manually searching policies, contracts, research papers and technical documentation. DocuMind demonstrates how evidence-grounded conversational search can reduce this effort while retaining traceable references.

| Objective | Implementation |
|---|---|
| Document understanding | PDF and Word ingestion and text chunking |
| Semantic retrieval | Sentence Transformer embeddings and FAISS |
| Hybrid search | Dense similarity and BM25 with reciprocal rank fusion |
| Answer generation | Cohere Command R API |
| Document summarization | Representative chunk sampling |
| Transparency | Evidence IDs, document names and page/location references |
| Persistence | SQLite document and conversation history |

## 02 · Core features

| Feature | Description |
|---|---|
| Document ingestion | Upload and index PDF and Word documents |
| OCR | Optional extraction support for scanned documents; requires OCR dependencies |
| Duplicate detection | SHA-256 document hashing |
| Semantic search | Meaning-based retrieval using local embeddings |
| Hybrid retrieval | Combine dense and lexical ranking |
| Reranking | Optional cross-encoder relevance scoring |
| Document overview | Summaries, main topics and key points using sampled chunks |
| Question answering | Evidence-grounded extractive or synthesized responses |
| Follow-up questions | Previous answered question used for query expansion |
| Document selection | Restrict retrieval to selected document IDs |
| Source citations | References to retrieved excerpts and document locations |
| Unsupported questions | Refusal when evidence is insufficient |
| History management | Persistent session history and deletion support |
| Monitoring | Prometheus metrics and optional Grafana |

## 03 · Application screenshots

Add actual screenshots under `docs/images/` and uncomment the corresponding image embeds.

### 3.1 Document intelligence dashboard
<img width="959" height="413" alt="image" src="https://github.com/user-attachments/assets/dd3146b7-6939-4896-a5f9-e17700440545" />


### 3.2 Document upload and indexing
<img width="944" height="400" alt="image" src="https://github.com/user-attachments/assets/30e1b50d-b94f-4679-81df-e015c134f910" />


### 3.3 AI question answering
<img width="953" height="395" alt="image" src="https://github.com/user-attachments/assets/dd9885a1-ebb5-48d0-9c08-94af17b3595b" />


### 3.4 Document summarization
<img width="947" height="410" alt="image" src="https://github.com/user-attachments/assets/8f76c146-36fe-439f-af62-6cd7e30aada9" />

### 3.5 Conversation history
<img width="951" height="405" alt="image" src="https://github.com/user-attachments/assets/1fbdc117-9943-4324-b66c-f64bea09d7bb" />


### 3.6 Performance
<img width="949" height="415" alt="image" src="https://github.com/user-attachments/assets/bd54a80f-dcda-457c-9070-693a64a82dc7" />


## 04 · Technology stack

| Component | Technology |
|---|---|
| Programming | Python 3.11 recommended |
| Embeddings | Hugging Face Sentence Transformers, all-MiniLM-L6-v2 |
| Vector search | FAISS |
| Lexical retrieval | BM25 |
| Reranking | ms-marco-MiniLM-L-6-v2 cross-encoder |
| LLM | Cohere Command R |
| Backend | FastAPI, Uvicorn |
| Dashboard | Streamlit |
| Database | SQLite |
| Configuration | python-dotenv |
| Monitoring | Prometheus, Grafana |
| Deployment | Docker, Docker Compose |

## 05 · System architecture

```mermaid
flowchart TD
    A[PDF and Word documents] --> B[Text extraction and chunking]
    B --> C[Sentence Transformer embeddings]
    C --> D[(SQLite document and embedding storage)]
    D --> E[FAISS and BM25 hybrid retrieval]
    F[Streamlit dashboard] --> G[FastAPI]
    G --> H{Question intent}
    H -->|Specific question| E
    H -->|Document overview| I[Representative document chunks]
    D --> I
    E --> J[Optional cross-encoder reranking]
    J --> K[Evidence selection]
    I --> K
    K --> L{Sufficient evidence}
    L -->|Yes| M[Cohere API or extractive mode]
    L -->|No| N[Refusal]
    M --> O[Citation validation and answer]
    O --> G
    N --> G
    G --> P[(SQLite conversation history)]
    G --> Q[Prometheus metrics]
    Q --> R[Grafana]
```

## 06 · Project structure

```text
DocuMind/
├── DocuMind/
│   ├── __init__.py
│   ├── config.py
│   ├── engine.py
│   ├── ingest.py
│   ├── retrieval.py
│   └── store.py
├── api.py
├── app.py
├── streamlit_app.py
├── benchmark.py
├── scripts/
│   └── download_models.py
├── tests/
├── monitoring/
│   ├── prometheus.yml
│   └── grafana/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .dockerignore
├── .gitignore
├── .env.example
├── .env                   # Local only; never commit
├── data/                  # Runtime data; never commit private documents
├── docs/images/            # Suggested screenshot directory
└── README.md
```

## 07 · Getting started

### Prerequisites

Python 3.11, pip, VS Code, internet access for Cohere and initial model downloads, and a Cohere API key. Git and Docker Desktop are optional. OCR may require additional system dependencies.

Open the project folder in VS Code and run in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If activation is blocked, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and activate again.

### Configure Cohere

Create an API key through https://dashboard.cohere.com/ and copy the example configuration if a local `.env` does not already exist:

```powershell
Copy-Item .env.example .env
```

Edit `.env` locally:

```dotenv
COHERE_API_KEY=your_cohere_api_key_here
COHERE_MODEL=command-r-08-2024
ANSWER_MODE=synthesis
OFFLINE_MODE=false
MIN_SIMILARITY=0.42
EMBEDDING_BACKEND=sentence_transformers
RERANK=true
OCR_ENABLED=true
```

Replace only the placeholder with your actual key. Never commit `.env`. Model availability and API quotas depend on the Cohere account. Answer generation uses the Cohere API; no paid AWS infrastructure is required.

## 08 · Run the application

### Terminal 1 — FastAPI backend

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Wait for startup completion. API documentation: http://127.0.0.1:8000/docs

### Terminal 2 — Streamlit dashboard

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run streamlit_app.py
```

Open http://localhost:8501 and keep the backend running. First use may download embedding and reranking models.

### Optional Docker Compose deployment

Ensure `.env` is excluded from the Docker build context through `.dockerignore`. The Compose configuration passes the API key at runtime. Stop conflicting local servers first.

```powershell
docker compose up --build -d
docker compose ps
```

| Service | Local address |
|---|---|
| FastAPI | http://localhost:8000 |
| Streamlit | http://localhost:8501 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

Stop services using `docker compose down`. Do not add `-v` unless you intend to delete stored volumes.

## 09 · Application workflow

1. Upload a readable PDF or Word document.
2. Wait for text extraction, embedding and indexing.
3. Select the relevant document or documents.
4. Choose synthesis mode for natural-language answers.
5. Ask a specific question or request a document summary.
6. Inspect citations and verify the original passages.
7. Review or delete conversation history as needed.

Example questions:

- What is this document about?
- Generate a document summary.
- What are the main topics?
- Explain a technical concept mentioned in the document.
- What are the key points?

## 10 · Models and document data

| Model / component | Purpose |
|---|---|
| all-MiniLM-L6-v2 | Local semantic text embeddings |
| FAISS IndexFlatIP | Inner-product search over normalized embeddings |
| BM25 | Keyword-based relevance |
| Reciprocal rank fusion | Combine lexical and dense rankings |
| ms-marco-MiniLM-L-6-v2 | Optional cross-encoder reranking |
| command-r-08-2024 | Configured Cohere answer-generation model |
| HashingVectorizer | Lightweight lexical embedding fallback for explicit test configuration |

The application uses user-uploaded documents rather than a fixed training dataset. Pretrained models are used for inference; no custom LLM training is required. Changing the embedding configuration may require re-indexing documents or using a new data directory.

## 11 · Explainability and citations

DocuMind associates evidence with numeric IDs, document names, page or location information and source excerpts. Generated claims are checked for valid evidence references.

| Mode | Behavior |
|---|---|
| Extractive | Return selected document excerpts without LLM generation |
| Strict | Ask Cohere to select directly relevant excerpts |
| Synthesis | Ask Cohere to generate claims supported by evidence IDs |

Citation validation is structural, not proof that every claim is semantically entailed. General document requests use representative chunks (up to 12 in the updated overview approach), not exhaustive full-document analysis. When generation fails, the engine may fall back to extractive evidence.

## 12 · API and configuration

Use the interactive Swagger documentation at http://127.0.0.1:8000/docs to inspect the exact routes and request schemas in your installed version.

| Setting | Purpose |
|---|---|
| COHERE_API_KEY | Secret API credential |
| COHERE_MODEL | Generation model identifier |
| ANSWER_MODE | Default answer mode |
| OFFLINE_MODE | Restrict local model loading to cached files when true; does not make Cohere offline |
| MIN_SIMILARITY | Dense retrieval threshold |
| EMBEDDING_BACKEND | Embedding implementation |
| RERANK | Enable optional cross-encoder reranking |
| DocuMind_DATA | Local storage directory |
| OCR_ENABLED | Enable optional OCR |

## 13 · Monitoring, benchmarking and testing

Prometheus and Grafana provide optional infrastructure monitoring. Use the metrics endpoint at http://127.0.0.1:8000/metrics if exposed by the running API.

```powershell
python -m pytest -v
python benchmark.py --help
```

Review benchmark arguments before running the benchmark. Evaluate retrieval quality, answer correctness, citation validity, refusal behavior and end-to-end latency on representative documents. Measure extractive and Cohere synthesis modes separately.

No verified post-migration latency, accuracy or enterprise-scale performance figures are claimed here. The latest Cohere integration requires end-to-end testing.

## 14 · Security and GitHub deployment

Keep secrets and private documents out of version control. Include these rules in `.gitignore` and exclude secrets from `.dockerignore` as well:

```gitignore
.env
.env.*
!.env.example
.venv/
data/
__pycache__/
*.sqlite3
*.sqlite3-wal
*.sqlite3-shm
```

Before pushing:

```powershell
git check-ignore -v .env
git ls-files -- .env
git add README.md
git commit -m "Update DocuMind project documentation"
git push origin main
```

The `git ls-files` command should return nothing. Check other staged files and prior commits for secrets too. Revoke exposed credentials and clean affected history before publishing. Local storage does not imply confidential or offline generation: Cohere receives selected excerpts and questions. Production authentication, authorization and compliance have not been verified.

## 15 · Known limitations

- Cohere generation requires internet access, a valid key and available API quota.
- Broad summaries sample document chunks and may omit sections.
- OCR quality depends on scan quality and installed dependencies.
- Retrieval may miss relevant passages or refuse valid questions.
- Citation validation does not guarantee factual correctness.
- Follow-up context is limited; complex multi-turn reasoning is not guaranteed.
- SQLite and local indexing are prototype-oriented; enterprise-scale capacity has not been established.
- Live integration tests, screenshots and production security validation are not included in this documentation.

## 16 · Roadmap

- [ ] Add hierarchical full-document summarization and robust multi-document comparisons.
- [ ] Evaluate retrieval recall and answer faithfulness using labeled questions.
- [ ] Improve conversational context and citation entailment checks.
- [ ] Add enterprise authentication, document permissions and audit trails.
- [ ] Evaluate large-scale vector storage and indexing performance.
- [ ] Add automated end-to-end Cohere integration and load tests.

## 17 · Contributing

Create a feature branch, document changes, test affected workflows and submit a pull request with reproducible results. Never commit API credentials or private documents.

## 18 · License

No license has been confirmed. Select an appropriate repository license before granting redistribution rights and review third-party model and dependency terms.

---

**DocuMind AI · Intelligent Document Understanding with Evidence-Grounded AI**

Built for academic exploration of retrieval-augmented generation, natural language processing and enterprise document intelligence.
