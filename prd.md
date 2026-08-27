# 📚 AI Document Q&A Engine — Product Requirements Document (PRD)

| Field       | Value                                  |
|-------------|----------------------------------------|
| **Project** | RAG Document Q&A Engine                |
| **Version** | 1.0 (MVP)                              |
| **Status**  | ✅ Approved                            |
| **Author**  | <your-name>                            |
| **Created** | 2025-01-XX                             |
| **Updated** | 2025-01-XX                             |
| **Reviewers**| Engineering Lead, Product              |

---

## 1. Executive Summary

Build a web-based tool that lets users **upload up to 50 PDFs**, then **chat with them** in natural language. Every answer must include **citations linking back to the source document and page number** so users can verify facts.

The product turns a pile of unsearchable PDFs into an interactive, cited knowledge assistant.

---

## 2. Problem Statement

> "I have 50+ research papers / contracts / manuals sitting in a folder. Finding the one paragraph that answers my question takes 10+ minutes per lookup. Ctrl+F doesn't work for meaning-based questions."

### Pain Points

| # | Pain | Impact |
|---|------|--------|
| 1 | Manual search across dozens of PDFs | Wasted hours weekly |
| 2 | Keyword search misses paraphrases | Incomplete answers |
| 3 | No way to verify what LLMs claim | Hallucinations, distrust |
| 4 | Summaries lose the source | No traceability |

---

## 3. Goals & Non-Goals

### 🎯 Goals
- **G1.** Answer factual questions about uploaded PDFs in <10 seconds.
- **G2.** Provide clickable citations to every claim.
- **G3.** Support up to 50 PDFs (~500 pages) per workspace.
- **G4.** Refuse to answer if the documents don't contain the answer (no hallucination).

### 🚫 Non-Goals (v1)
- Multi-user collaboration / shared libraries
- Writing / editing PDFs
- Video or image-only documents
- Mobile native apps (responsive web only)
- Fine-tuning models on user data (privacy risk)

---

## 4. Target Users & Personas

### Persona 1 — "Maya" the Researcher
- Grad student, 200+ academic PDFs
- Needs: quick literature review, citation extraction
- Tech level: high
- Pain: manually reading 30 papers to find "who first proposed X?"

### Persona 2 — "Raj" the Lawyer
- Handles 50+ contracts per case
- Needs: clause lookup, comparison across documents
- Tech level: medium
- Pain: searching "force majeure" across 20 PDFs with different phrasings

### Persona 3 — "Sam" the Product Analyst
- Reads manuals, tickets, internal docs
- Needs: onboarding answers, quick lookups
- Tech level: medium
- Pain: documentation sprawl

---

## 5. User Stories

| ID  | As a...           | I want to...                         | So that...                          |
|-----|-------------------|--------------------------------------|-------------------------------------|
| US-1| Researcher        | Upload multiple PDFs at once         | I can build a corpus in one step    |
| US-2| Researcher        | Ask natural-language questions       | I don't need to know exact terms    |
| US-3| Researcher        | See which document/page sourced each answer | I can verify and cite it         |
| US-4| Lawyer            | Compare clauses across documents     | I can spot inconsistencies          |
| US-5| Analyst           | Get a short, focused answer          | I'm not reading a whole page        |
| US-6| Any user          | Delete documents from the library    | I can rotate sensitive files        |
| US-7| Any user          | Continue past conversations          | I can build on previous context     |

---

## 6. Functional Requirements (FR)

### 6.1 Ingestion
| ID    | Requirement                                                                 | Priority |
|-------|-----------------------------------------------------------------------------|----------|
| FR-1.1| User can upload multiple PDFs (drag-drop or file picker)                    | P0       |
| FR-1.2| System splits each PDF into overlapping text chunks (~1000 chars)           | P0       |
| FR-1.3| System preserves page number and filename in chunk metadata                 | P0       |
| FR-1.4| System embeds each chunk via an embedding model                             | P0       |
| FR-1.5| User can delete a document → all its vectors are removed                    | P1       |
| FR-1.6| System rejects non-PDF uploads with a clear error                           | P1       |
| FR-1.7| System handles PDFs up to 100 pages without timeout                         | P2       |

### 6.2 Retrieval & Answering
| ID    | Requirement                                                                 | Priority |
|-------|-----------------------------------------------------------------------------|----------|
| FR-2.1| User can type a natural-language question in a chat box                     | P0       |
| FR-2.2| System retrieves the top-K most relevant chunks (K=5 by default)            | P0       |
| FR-2.3| System feeds chunks + question to an LLM to generate an answer              | P0       |
| FR-2.4| Answer displays source citations in the form `[1] file.pdf, p.4`            | P0       |
| FR-2.5| System returns "I don't know" when relevance scores are below threshold     | P0       |
| FR-2.6| Response streams token-by-token (feels like ChatGPT)                        | P1       |
| FR-2.7| User can adjust retrieval K and temperature                                 | P2       |

### 6.3 Chat Experience
| ID    | Requirement                                                                 | Priority |
|-------|-----------------------------------------------------------------------------|----------|
| FR-3.1| Chat history persists across page reloads                                   | P0       |
| FR-3.2| User can start a new conversation                                           | P1       |
| FR-3.3| User can copy any message                                                   | P2       |
| FR-3.4| Markdown rendering for answers (lists, code, bold)                          | P1       |

---

## 7. Non-Functional Requirements (NFR)

| ID    | Category      | Requirement                                                              |
|-------|---------------|--------------------------------------------------------------------------|
| NFR-1 | Performance   | Question → first token appears in <3s                                    |
| NFR-2 | Performance   | Question → full answer completes in <10s                                 |
| NFR-3 | Performance   | Ingest 50 PDFs (~5000 chunks) in <15 min                                 |
| NFR-4 | Availability  | Uptime ≥ 99% during business hours                                       |
| NFR-5 | Security      | API keys stored only server-side, never exposed to browser               |
| NFR-6 | Security      | HTTPS required in production                                             |
| NFR-7 | Privacy       | Documents never leave the customer's database (OpenAI calls are transient)|
| NFR-8 | Scalability   | Support 50 concurrent users in MVP; 1000 in V2                           |
| NFR-9 | Usability     | Task-completion rate ≥ 80% for first-time users within 3 minutes         |
| NFR-10| Mobile        | Fully responsive down to 375px width                                     |
| NFR-11| Accessibility | WCAG AA (keyboard nav, contrast, screen reader)                          |

---

## 8. User Flow

```
┌──────────────┐
│  Landing page│
│  [Get Started]
└──────┬───────┘
       │
       ▼
┌───────────────────────────┐
│  Upload Screen            │
│  ┌────────────────────┐   │
│  │  📁 Drop PDFs here │   │
│  └────────────────────┘   │
│  [Ingest]                 │
└──────┬────────────────────┘
       │ progress bar → "Ingested 247 chunks"
       ▼
┌───────────────────────────────────┐
│  Chat Screen                      │
│  ┌─────────────────────────────┐  │
│  │  User: What is GPT-3?       │  │
│  │  🤖: GPT-3 is a model...  [1]│ │
│  │     [1] gpt3.pdf, p.12      │  │
│  │  User: How many parameters? │  │
│  │  🤖: 175 billion [2]         │  │
│  └─────────────────────────────┘  │
│  [Ask a question...    ] [Send]   │
└───────────────────────────────────┘
```

---

## 9. Success Metrics (MVP)

| Metric                     | Target (MVP)   | Target (V2) |
|----------------------------|----------------|-------------|
| Ingestion success rate     | ≥ 95%          | ≥ 99%       |
| Answer acceptance rate 🎉  | ≥ 75%          | ≥ 85%       |
| Citation click-through     | ≥ 40%          | ≥ 60%       |
| Median time-to-first-token | < 3s           | < 1.5s      |
| Weekly active users        | 10 (beta)      | 100         |
| Cost per 100 questions     | < $0.50        | < $0.15     |

### North Star Metric
> **"Verified Answer Rate"** — % of answers where user clicks a citation and the content matches the answer.

---

## 10. Scope / Roadmap

### 🅰️ MVP (Weeks 1–2)
- Single-user, Streamlit UI
- PDF upload + ingestion
- Top-K retrieval + OpenAI answer
- Basic citations
- One persistent chat session

### 🅱️ V1 (Weeks 3–5)
- React (Next.js) frontend
- FastAPI backend
- Streaming responses (SSE)
- Chat history (localStorage / DB)
- Delete document feature
- Markdown rendering

### 🅲️ V2 (Weeks 6–10)
- Auth (NextAuth / Clerk)
- Multiple workspaces per user
- Hybrid search (BM25 + vectors)
- Re-ranker
- PDF viewer with highlighted paragraph
- Export conversations (PDF / Markdown)

### 🅳 V3 (Months 3–6)
- Multi-modal (images in PDFs via GPT-4o vision)
- Table extraction
- Agentic queries (search → summarize → compare)
- Public API + rate limits
- Billing / usage dashboard

---

## 11. Risks

| # | Risk                                       | Likelihood | Impact | Mitigation |
|---|--------------------------------------------|------------|--------|------------|
| R1| Hallucinated answers with wrong citations  | Medium     | High   | Prompt constraints + threshold gating |
| R2| Embedding API cost spikes                  | Low        | Medium | Use `text-embedding-3-small`, cache queries |
| R3| Scanned PDFs (no text) → empty chunks      | High       | Medium | Add OCR (Tesseract) in V1 |
| R4| Large PDFs timeout ingestion               | Medium     | Medium | Async workers in V2 |
| R5| Users expect ChatGPT-level quality         | High       | Medium | Onboarding banner: "Answers are limited to your documents" |

---

## 12. Acceptance Criteria (Definition of Done)

The MVP is complete when:

- [ ] A new user can upload 5 PDFs, ingest them, and get a cited answer within 10 minutes total.
- [ ] Every assistant message contains at least 1 citation `[n]` pointing to a real page.
- [ ] Removing a document removes its vectors from search results.
- [ ] The app never shows a stack trace to the end-user.
- [ ] All FRs marked P0 are implemented and tested.
- [ ] Deployment runs with `uvicorn + streamlit` (or equivalent) without manual fixes.

---

## 13. Open Questions

- Q1: Do we support password-protected PDFs? *(Tentative: No for MVP)*
- Q2: Max file size per upload? *(Tentative: 25 MB)*
- Q3: Should answers have a "confidence" score shown to users? *(Tentative: V2)*

---

## 14. Approvals

| Role             | Name | Date | Signature |
|------------------|------|------|-----------|
| Product Owner    |      |      |           |
| Tech Lead        |      |      |           |
| Design Lead      |      |      |           |