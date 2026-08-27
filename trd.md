# ⚙️ AI Document Q&A Engine — Technical Requirements Document (TRD)

| Field        | Value                                  |
|--------------|----------------------------------------|
| **Project**  | RAG Document Q&A Engine                |
| **Version**  | 1.0                                    |
| **Linked to**| PRD v1.0                               |
| **Author**   | <your-name>                            |
| **Status**   | ✅ Reviewed                            |

---

## 1. System Overview

The system has **three planes**:

1. **Ingestion Plane** — Convert PDFs into embedded chunks stored in a vector database.
2. **Retrieval Plane** — On a question, embed it, find nearest chunks, filter/rank.
3. **Generation Plane** — Prompt an LLM with retrieved context + question; stream answer back with citations.

---

## 2. Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                          CLIENT                                 │
│  ┌─────────────┐                  ┌──────────────────────────┐ │
│  │ Streamlit   │   (MVP)          │ Next.js / React (V1+)    │ │
│  └─────┬───────┘                  └───────────┬──────────────┘ │
└────────┼──────────────────────────────────────┼─────────────────┘
         │ HTTP (local)                         │ HTTP + SSE
         ▼                                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                    API / APPLICATION LAYER                      │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────────────┐    │
│  │ Ingest.py    │  │ FastAPI app  │  │  /api/ask-stream   │    │
│  │ (CLI)        │  │  /api/upload │  │  (SSE handler)     │    │
│  └──────────────┘  └──────┬───────┘  └────────────────────┘    │
└───────────────────────────┼─────────────────────────────────────┘
                            ▼
        ┌────────────────────────────────────────┐
        │         CORE RAG MODULES               │
        │  ┌────────┐ ┌──────────┐ ┌──────────┐ │
        │  │ Chunker│ │ Embedder │ │ Retriever│ │
        │  └────────┘ └──────────┘ └──────────┘ │
        │  ┌──────────────────────────────────┐  │
        │  │        LLM Generator             │  │
        │  └──────────────────────────────────┘  │
        └────────┬────────────────────┬──────────┘
                 ▼                    ▼
        ┌─────────────────┐  ┌─────────────────┐
        │  ChromaDB       │  │  OpenAI API     │
        │  (persist)      │  │  embeddings +   │
        │                 │  │  chat completion│
        └─────────────────┘  └─────────────────┘
```

---

## 3. Technology Stack & Rationale

| Layer           | MVP Choice            | Production Choice     | Why |
|-----------------|-----------------------|-----------------------|-----|
| Language        | Python 3.11           | Python 3.11           | Best ML ecosystem |
| PDF Parsing     | `PyMuPDF`             | `Unstructured.io`     | Speed, table support |
| Chunking        | `langchain.RecursiveCharacterTextSplitter` | Same | Proven, configurable |
| Embeddings      | OpenAI `text-embedding-3-small` | Same / `bge-large` | Cheap, 1536-d, high quality |
| Vector DB       | ChromaDB (embedded)   | Qdrant / Pinecone     | Zero-ops vs. scalable |
| LLM             | `gpt-4o-mini`         | `gpt-4o` / `claude-3.5-sonnet` | Cost/quality tradeoff |
| Framework       | LangChain             | LangChain / LlamaIndex | Standard primitives |
| Backend API     | — (Streamlit)         | FastAPI               | Async, OpenAPI, SSE |
| Frontend        | Streamlit             | Next.js 14 + Tailwind | Custom UX at scale |
| Persistence     | Local FS + Chroma     | Postgres + S3         | Production reliability |
| Deploy          | —                     | Railway / Vercel      | Free-tier friendly |

---

## 4. Component Specifications

### 4.1 PDF Ingestion (`src/ingest.py`)

- **Input:** PDF files from `./uploads/`
- **Output:** Vector documents persisted in `./chroma_store/`
- **Steps:**
  1. Enumerate PDFs with `Path.glob("*.pdf")`
  2. Load each with `PyMuPDFLoader` → list of `Document` objects
  3. Annotate metadata: `source_file`, `page_number`
  4. Split with `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)`
  5. Embed via `OpenAIEmbeddings(model="text-embedding-3-small")`
  6. Persist via `Chroma.from_documents(...)`

### 4.2 Retrieval (`src/retrieve.py`)

- **Input:** Query string
- **Output:** Top-K relevant chunks with metadata + relevance scores
- **Method:**
  ```python
  vector_store.similarity_search_with_relevance_scores(query, k=5)
  ```
- **Filter:** Drop any result with score < 0.3 (unrelated → refuse to answer)

### 4.3 Generation (`src/generate.py`)

- **Input:** Question + retrieved chunks
- **Prompt structure:**
  ```
  System: "Answer ONLY from context. Cite [1][2]. If unsure, refuse."
  User:   "Context:\n[1] (file, page): ... \n\nQuestion: ...\n"
  ```
- **Model:** `gpt-4o-mini`, temperature=0.2
- **Output:** Answer text + list of citations

### 4.4 API Server (`backend/api.py`)

| Endpoint            | Method | Request                     | Response                            |
|---------------------|--------|-----------------------------|-------------------------------------|
| `/api/health`       | GET    | —                           | `{status:"ok",docs:N,chunks:M}`     |
| `/api/upload`       | POST   | multipart `files[]`         | `{chunks_stored:N, files:[...]}`    |
| `/api/documents`    | GET    | —                           | `{count:N, documents:[...]}`        |
| `/api/ask`          | POST   | `{query, k}`                | `{answer, sources, scores}`         |
| `/api/ask-stream`   | POST   | `{query, k}`                | SSE stream (see §5)                 |
| `/api/delete/:id`   | DELETE | —                           | `{deleted:true}`                    |

---

## 5. API Contracts (JSON)

### 5.1 Ask — Normal Response

```http
POST /api/ask
Content-Type: application/json

{ "query": "What is backpropagation?", "k": 5 }
```

```json
{
  "answer": "Backpropagation is an algorithm used to train neural networks [1]...",
  "sources": [
    { "index": 1, "file": "ml-101.pdf", "page": 3, "score": 0.91 },
    { "index": 2, "file": "ml-101.pdf", "page": 7, "score": 0.78 }
  ],
  "relevance_scores": [0.91, 0.78, 0.65, 0.41, 0.38]
}
```

### 5.2 Ask — Streamed Response (SSE)

Each frame is a `data:` line followed by `\n\n`:

```
data: {"type":"sources","data":[{"index":1,"file":"ml-101.pdf","page":3,"score":0.91}]}

data: {"type":"token","data":"Back"}

data: {"type":"token","data":"prop"}

data: {"type":"token","data":"agation"}

...

data: [DONE]
```

---

## 6. Data Model

### 6.1 Vector Store Schema (ChromaDB)

```json
{
  "id": "chunk_<uuid>",
  "embedding": [0.023, -0.141, ...],   // 1536 floats (OpenAI small)
  "document": "The chunk's raw text",
  "metadata": {
    "source_file": "gpt3_paper.pdf",
    "page_number": 12,
    "chunk_index": 45,
    "workspace_id": "default",
    "created_at": "2025-01-XXT00:00:00Z"
  }
}
```

### 6.2 File Storage Layout

```
./uploads/                # source PDFs (single source of truth)
./chroma_store/           # ChromaDB persistence (sqlite3 + HNSW index)
./logs/                   # application logs
./conversations/          # (V1) chat history per user/session
```

---

## 7. Folder Structure

```
rag-engine/
├── .env                    # secrets (gitignored)
├── .gitignore
├── requirements.txt
├── PRD.md
├── TRD.md
├── README.md
├── backend/
│   ├── __init__.py
│   ├── api.py              # FastAPI server
│   ├── ingest.py           # PDF → chunks → vectors
│   ├── retrieve.py         # Query → top-k
│   ├── generate.py         # Chunks + Q → LLM
│   └── prompts.py          # System/user prompt templates
├── uploads/                # PDFs (gitignored)
├── chroma_store/           # Vector DB (gitignored)
├── tests/
│   ├── test_ingest.py
│   ├── test_retrieve.py
│   └── test_api.py
├── scripts/
│   └── reingest.sh
└── frontend/               # (V1+) Next.js app
    ├── package.json
    └── src/...
```

---

## 8. Configuration & Environment

### 8.1 Environment Variables

| Key                | Required | Example                       | Purpose                          |
|--------------------|----------|-------------------------------|----------------------------------|
| `OPENAI_API_KEY`   | ✅       | `sk-...`                      | Embeddings + LLM                 |
| `EMBEDDING_MODEL`  | ❌       | `text-embedding-3-small`      | Overridable                      |
| `LLM_MODEL`        | ❌       | `gpt-4o-mini`                 | Overridable                      |
| `CHUNK_SIZE`       | ❌       | `1000`                        | Tweak chunking                   |
| `CHUNK_OVERLAP`    | ❌       | `150`                         |                                  |
| `RETRIEVAL_K`      | ❌       | `5`                           | Default top-K                    |
| `MIN_SCORE`        | ❌       | `0.3`                         | Refuse below this                |
| `ALLOWED_ORIGINS`  | ✅ (prod)| `https://app.example.com`     | CORS                             |

### 8.2 Secrets Management
- `.env` locally (never committed)
- Railway / Vercel env vars in production
- Rotate OpenAI key quarterly
- Never log prompt content that contains PII

---

## 9. Security

| Area             | Mitigation |
|------------------|-----------|
| **Transport**    | HTTPS mandatory in production (HSTS header) |
| **API keys**     | Backend-only; never embedded in JS bundle |
| **File upload**  | Validate MIME (`application/pdf`) AND magic bytes `%PDF-` |
| **Size limits**  | Max 25 MB per file, 100 MB per request |
| **Prompt injection** | Wrap user content in `<user_text>...</user_text>` markers; instruct LLM to treat as data |
| **Rate limiting**| `slowapi` in FastAPI: 60 req/min/IP for MVP |
| **Auth**         | Optional (V2) — NextAuth / Clerk, JWT |
| **CORS**         | Explicit allowlist, no `*` in prod |
| **Logs**         | Never log full prompt/answer; log metadata only |

---

## 10. Performance Targets

| Operation                | Budget          |
|--------------------------|-----------------|
| Load 1-page PDF          | < 50 ms         |
| Chunking 1000 pages      | < 30 s          |
| Embedding 5000 chunks    | < 15 min        |
| Vector search over 5K    | < 100 ms        |
| OpenAI embedding call    | ~200 ms / query |
| OpenAI LLM (400 tok)     | 1.5–3 s         |
| End-to-end question      | < 8 s           |
| Concurrent users (MVP)   | 50              |

### Optimization Levers
- Batch embedding requests (up to 2048 chunks per API call)
- Cache query → embedding in Redis (V2)
- Use `gpt-4o-mini` with streaming for perceived speed
- Add HNSW parameters (`ef_search=128`) for recall/speed tuning

---

## 11. Error Handling

| Situation                        | Behavior                                              |
|----------------------------------|-------------------------------------------------------|
| Non-PDF upload                   | HTTP 400 + clear message                              |
| Corrupted / unreadable PDF       | Skip file, log warning, return partial success        |
| OpenAI rate limit (429)          | Retry with exponential backoff (3 attempts)           |
| LLM empty / refusal              | Return "I couldn't find an answer in the documents."  |
| ChromaDB missing index           | Auto-recreate empty; ask user to re-ingest            |
| Network failure to OpenAI        | 503 with `Retry-After` header                         |

---

## 12. Logging & Observability

- **Library:** Python `logging` (JSON formatter in prod)
- **Fields:** timestamp, level, request_id, user_id, action, duration_ms
- **Metrics (V2):**
  - `ingest.chunks_stored` (counter)
  - `retrieval.top_score` (histogram)
  - `generation.latency_ms` (histogram)
  - `api.error_rate` (counter by status)
- **Tracing:** LangSmith or OpenTelemetry in V2
- **No PII in logs** — never log user question text in prod (opt-in debug only)

---

## 13. Testing Strategy

| Layer         | Tool            | Coverage Target |
|---------------|-----------------|-----------------|
| Unit          | `pytest`        | ≥ 70%           |
| Integration   | `pytest` + fixture PDFs | Every API endpoint  |
| E2E           | Playwright (V2) | Critical happy path |
| RAG Quality   | `ragas` or manual eval set | Faithfulness, relevance |
| Load          | `locust`        | 50 concurrent   |

### Sample Test

```python
# tests/test_retrieve.py
def test_returns_top_k():
    results = retrieve("What is backprop?", k=5)
    assert len(results) == 5
    assert all(r[1] > 0.3 for r in results)
```

---

## 14. Deployment Plan

### MVP (Streamlit only)
```bash
streamlit run src/app.py   # runs on :8501
```
- Hosting: Streamlit Community Cloud (free) or Railway

### V1 (FastAPI + Next.js)
```
Frontend  →  Vercel (auto from GitHub push)
Backend   →  Railway / Fly.io
Vector DB →  Railway volume (Chroma persists)
```

### Dockerfile (backend)
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "backend.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

### CI/CD (GitHub Actions)
1. On `push` → run tests → lint
2. On `main` merge → deploy backend
3. Vercel auto-deploys frontend

---

## 15. Cost Estimate (per 1000 users, 100 queries each)

| Line item               | Unit price             | Monthly            |
|-------------------------|------------------------|--------------------|
| Embedding (one-time ingest) | $0.02 / 1M tokens | $5.00 (all 50 PDFs) |
| LLM (100K queries)      | $0.60 / 1M in + $2.40 out | ~$45 |
| Hosting (Railway + Vercel) | Small tier          | $10 |
| Chroma (embedded, free) | —                      | $0 |
| **Total**               |                        | **~$60/month** |

---

## 16. Technical Risks & Mitigations

| Risk                                        | Mitigation |
|---------------------------------------------|------------|
| ChromaDB doesn't scale past ~500K vectors   | Migrate to Qdrant/Pinecone in V2 |
| LangChain version breakages                 | Pin versions in `requirements.txt` |
| PDF parsing fails on image-heavy docs       | Add OCR pipeline (Tesseract/GPT-4 vision) |
| OpenAI cost spike from runaway traffic      | Daily usage cap + alerts |
| Vector search returns irrelevant chunks     | Add re-ranker (`bge-reranker`, `CohereRerank`) |

---

## 17. Future Enhancements (post-V2)

- Hybrid BM25 + dense retrieval
- Cross-encoder re-rankers
- Agentic query decomposition (multi-hop questions)
- Multi-modal support (charts, figures via GPT-4o vision)
- Table-aware chunking (extract tables separately)
- Fine-tuned embeddings for domain
- Real-time collaborative workspaces
- Export chat as PDF with linked citations

---

## 18. Coding Standards

- Python: `black` + `ruff` for formatting/lint
- TypeScript: ESLint + Prettier + strict `tsconfig`
- Commit convention: Conventional Commits (`feat:`, `fix:`, `chore:`)
- PR review: at least 1 approval
- Test coverage: fail CI if < 70%
- Documentation: docstrings on every public function

---

## 19. Sign-off

| Role              | Name | Date |
|-------------------|------|------|
| Tech Lead         |      |      |
| Backend Engineer  |      |      |
| Frontend Engineer |      |      |
| DevOps            |      |      |