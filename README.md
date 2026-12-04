# Nexus RAG — Plug-and-Play Document Intelligence Workbench

> **Assignment Submission — AI Forward Deployed Engineer (Option 1: Chat With Your Docs)**  
> **Live Demo:** `https://nexus-rag-5njg.onrender.com` · **OpenAPI Docs:** `https://nexus-rag-5njg.onrender.com/docs`  
> A modular, provider-agnostic conversational RAG system built in TypeScript (`Node.js + Fastify + React`) where LLMs, embedding models, vector stores, chunking strategies, retrieval modes, and domain profiles are dynamically swappable at runtime with zero hardcoded vendor lock-in.

---

## 1. Quick Setup Instructions

### Option A: Run Locally (Zero External Infra Required)

**Prerequisites:** Node.js `>= 20` (tested on `v22.23.5`) and `npm`.

```bash
# 1. Install workspace dependencies
npm install

# 2. Configure environment defaults (optional — keys can also be entered in the UI)
cp .env.example .env

# 3. Start both Fastify API (port 4000) and React Vite UI (port 5173)
npm run dev
```

- **Web Workbench:** `http://localhost:5173`
- **API & Swagger OpenAPI Docs:** `http://localhost:4000/docs`

> **No Embedding Key? No Problem:** If `GEMINI_API_KEY` is not configured, the backend automatically defaults embeddings to `local-sparse` (`local-hash-tfidf-512`), pairing with BM25 hybrid retrieval so you can test the full RAG pipeline offline or with **only** a free `GROQ_API_KEY`.

### Option B: Run Single-URL Production Container (`Docker`)

```bash
cp .env.example .env
# Add GROQ_API_KEY / GEMINI_API_KEY / PINECONE_API_KEY as needed
docker compose up --build
```

Open `http://localhost:4000` (Fastify serves both `/api/*`, `/docs`, and the compiled React frontend on a single origin).

### Option C: Deploy Free on Render (Single URL)

1. Push this repository to GitHub (`render.yaml` is included at the repo root).
2. Create a **New Blueprint** (or Docker Web Service) on Render connected to the repo.
3. Set `GROQ_API_KEY`, `GEMINI_API_KEY`, and optionally `PINECONE_API_KEY` + `PINECONE_INDEX_NAME` in Render's environment variables.
4. Use **Pinecone** as the Vector Store in production so indexed vectors persist across free-tier container restarts.

### Run Verification Checks

```bash
npm run typecheck
npm test
npm run build
```

---

## 2. Architecture Overview

The backend follows **Hexagonal / Ports & Adapters Architecture** (`apps/api/src/domain/ports/*`) paired with a shared Zod contract package (`packages/shared`) so API schemas, provider catalogs, and runtime configuration stay in a single source of truth.

```mermaid
flowchart LR
    UI["React + Vite Workbench"] -->|REST + SSE /api/query/stream| API["Fastify API + Pino Logger"]

    subgraph Application ["Application Layer"]
        ING["IngestService"]
        QRY["QueryService (Multi-Step + Guardrails)"]
        EVL["EvalService"]
    end

    API --> ING
    API --> QRY
    API --> EVL

    subgraph Ports ["Pluggable Ports & Adapters"]
        PRS["DocumentParserPort (PDF / MD / TXT / Code / Transcript)"]
        CHK["ChunkingStrategyPort (Recursive / Markdown / Transcript)"]
        EMB["EmbeddingProviderPort (Gemini / Local-Sparse / OpenAI-Compat / Ollama)"]
        VEC["VectorStorePort (LocalHybridStore / Pinecone)"]
        LLM["LLMProviderPort (Groq / Gemini / OpenAI-Compat / Anthropic / Ollama)"]
        CAC["CachePort (In-Memory LRU+TTL / Redis-ready)"]
    end

    ING --> PRS --> CHK --> EMB --> VEC
    ING --> CAC
    QRY --> CAC
    QRY --> EMB
    QRY --> VEC
    QRY --> LLM
```

### Why This Design Fits a Forward Deployed Workflow
Instead of building four separate brittle prototypes, **Option 1 ("Chat With Your Docs")** serves as the flagship product while **Domain Profiles** (`General Documents`, `Meeting Transcripts`, `Code & Architecture`, `Career & JD Intelligence`, plus runtime **Custom Profiles**) adapt chunking, retrieval mode, and grounding prompts declaratively.

---

## 3. RAG & LLM Engineering Decisions (Options Considered & Trade-Offs)

### LLM Selection & Multi-Provider Abstraction
- **Options Considered:** Locking directly into OpenAI SDK, LangChain abstractions, or a single free provider (Groq).
- **Final Decision:** Built a lightweight **`LLMProviderPort`** with native `fetch` adapters for **Groq** (`llama-3.3-70b-versatile` default for sub-second free demos), **Google Gemini**, **OpenAI-compatible endpoints** (works with OpenAI, OpenRouter, Together, vLLM), **Anthropic**, and **Ollama**.
- **Trade-Off:** Writing thin native adapters instead of pulling in a heavy orchestration framework kept the bundle small, made SSE streaming transparent, and avoided version churn — at the cost of implementing provider request/response mapping ourselves.

### Embedding Strategy & Solving the "Groq Has No Embeddings" Gap
- **Problem:** Groq provides fast LLM inference, not general text embeddings.
- **Final Decision:** Decoupled `EmbeddingProviderPort` from `LLMProviderPort` and shipped:
  1. **Google Gemini Embeddings** (`gemini-embedding-001` / `text-embedding-004`) for free-tier dense semantic vectors.
  2. **`LocalSparseEmbedder`** (`local-hash-tfidf-512` FNV-1a unigram/bigram hashing) as a deterministic zero-API-key fallback (with automatic fallback toggle `autoFallbackToLocal` if an external embedding API fails or lacks a key).
  3. **OpenAI-compatible & Ollama** adapters for flexibility.
- **Backward Compatibility Safeguard:** Every stored chunk records `embeddingModel` and `embeddingDimensions`. Cosine similarity only compares vectors produced by compatible dimensions/models, and `PineconeVectorStore` runs a pre-flight index dimension check before upserting or querying.

### Vector Database & Caching
- **Vector Stores (`VectorStorePort`):**
  - **Local Default (`LocalHybridVectorStore`):** Persisted JSON store with **BM25 + Cosine Similarity fused via Reciprocal Rank Fusion (RRF)** — runs in 5 seconds with zero external DB setup.
  - **Cloud Adapter (`PineconeVectorStore`):** Uses Pinecone Serverless REST API with workspace namespaces and optional local BM25 mirror for hybrid fusion. Solves ephemeral disk resets on free cloud hosting.
- **Cache (`CachePort`):**
  - Implemented **`InMemoryLRUCache`** (bounded entries + TTL) for both **embedding deduplication** (hashed by `provider:model:chunkText`) and **query responses** (invalidated on workspace document changes). This protects Groq/Gemini free-tier rate limits without requiring a separate Redis instance on Day 1, while keeping a clean seam to swap in Redis (`REDIS_URL`).

### Chunking, Agentic Tool Calling & Retrieval
- **Pluggable Chunkers:** `RecursiveChunker` (general prose), `MarkdownCodeChunker` (preserves headings and function/class boundaries), and `TranscriptTurnChunker` (preserves speaker/timestamp turns).
- **Hybrid Retrieval (BM25 + Dense Vector RRF):** Pure vector search often misses exact identifiers (e.g., error codes, filenames, clinical trial IDs like `NCT-048912`), while pure BM25 misses paraphrases. RRF merges both ranked lists cleanly without needing cross-encoder GPU latency.
- **Agentic Tool-Use Loop + Verifier Sub-Agent (`executionMode: 'agentic' | 'fast'`):**
  - Instead of relying solely on a single static prompt, the **Orchestrator Agent** calls MCP-compatible workspace tools (`list_workspace_documents`, `search_knowledge_base` with optional filename filtering, `read_document_chunks`, and `get_workspace_stats`) across multiple turns using native function-calling across **Groq / OpenAI-compatible**, **Gemini**, and **Anthropic** (degrading gracefully to single-pass RAG if a custom model lacks tool calling).
  - A second **`GroundingVerifierAgent` Sub-Agent** (`enableVerifierAgent`) independently audits the draft answer against `[S1]..[Sn]` evidence before returning the final response.
  - External clients can also discover and invoke tools directly via `GET /api/mcp/tools` and `POST /api/mcp/call`.
- **Multi-Step Query Planning (Fast Mode):** Comparative or multi-clause queries (e.g., *"Compare Resume vs Job #2 and list missing skills"*) are decomposed into targeted sub-queries before merging deduplicated hits.

### Guardrails, Quality Controls & Observability
- **Input Guardrail:** Blocks prompt-injection/secret-exfiltration patterns before retrieval or LLM calls (`enableInjectionGuard` toggleable in UI).
- **Grounding & Abstention Guardrail:** When `strictGrounding` is enabled and zero relevant chunks are retrieved, the system abstains deterministically instead of calling the LLM to hallucinate. Answers lacking `[S#]` inline citations receive a transparent sources-consulted annotation.
- **Observability:** Fastify's **Pino** logger redacts API keys in request logs (`redact` paths), and every query returns a structured `TelemetryTrace` (`totalMs`, `embeddingMs`, `retrievalMs`, `llmMs`, `cacheHit`, token counts, estimated USD cost, and `AgentStepTrace[]`) displayed in the UI Telemetry tab.
- **Built-in Eval Harness:** `/api/eval` and the UI **Evals** tab bypass the query cache and score keyword recall, citation presence, expected file match, and abstention accuracy.

---

## 4. Productionizing & Scaling on a Hyperscaler (AWS / GCP / Azure / Cloudflare)

To take Nexus RAG from a single-container FDE prototype to multi-tenant enterprise production:

1. **Compute & Edge Routing:**
   - **AWS:** React static assets on **CloudFront + S3**; Fastify API on **ECS Fargate** (or AWS App Runner) behind an ALB with SSE streaming support.
   - **GCP / Azure / Cloudflare:** **Cloud Run** (GCP) or **Azure Container Apps** for scale-to-zero container APIs, with **Cloudflare** WAF/rate-limiting in front.
2. **Managed Storage & State (Replacing Local JSON Files):**
   - **Metadata:** Move `JsonMetadataStore` to **PostgreSQL (RDS / Cloud SQL / Neon)** with row-level tenant isolation.
   - **Vectors:** Use **Pinecone** (managed serverless) or **PostgreSQL + `pgvector`** for transactional consistency between documents and vector chunks.
   - **Cache & Rate Limiting:** Swap `InMemoryLRUCache` for **Managed Redis (ElastiCache / Upstash)** behind `CachePort` to share embedding/query caches across API replicas.
   - **Raw Files:** Store uploaded PDFs/transcripts in **S3 / GCS / R2** with presigned upload URLs and asynchronous ingestion workers (SQS / BullMQ) for large files.
3. **Security, Governance & Compliance (Critical for Healthcare / Pharma):**
   - Move user/tenant API keys into **AWS Secrets Manager / KMS** (never persist raw keys in browser `localStorage` in regulated environments).
   - Add **OIDC/JWT authentication** (Auth0 / Cognito) + per-workspace RBAC.
   - Add **PII/PHI redaction** (e.g., Presidio / AWS Comprehend Medical) prior to external LLM calls, or route sensitive workloads to **VPC-hosted / Bedrock / Azure OpenAI** private endpoints with BAA/HIPAA guarantees.
4. **Production Observability & Continuous Evals:**
   - Export Pino logs and **OpenTelemetry** traces to **Datadog / Grafana / Langfuse / Arize** to monitor P95 latency, retrieval hit-rate, and token burn per tenant.
   - Gate CI/CD deployments with a curated golden-dataset eval suite (faithfulness + context precision thresholds).

---

## 5. Engineering Standards Followed (and Consciously Skipped)

### Followed
- **Clean / Hexagonal Architecture & SOLID:** Strict separation between domain ports, application orchestrators, infrastructure adapters, and HTTP transport.
- **12-Factor Configuration & Validation:** Typed environment parsing via Zod (`apps/api/src/config/env.ts`) + runtime schema validation on all API inputs + OpenAPI docs at `/docs`.
- **Automated Testing & CI:** Vitest unit & integration tests covering chunkers, BM25/RRF math, LRU cache eviction, guardrails, and full Fastify API ingest -> query -> cache -> eval flows, automated via GitHub Actions (`.github/workflows/ci.yml`).
- **Secret Hygiene:** Pino log redaction for API keys and strict `.gitignore` exclusion of `.env` and runtime `data/`.

### Consciously Skipped Due to 1-Day Scope
- **User Authentication / Multi-Tenant DB:** Workspaces isolate knowledge logically, without OAuth/JWT login walls so evaluators can test immediately.
- **Async Background Queue for Huge Files:** Ingestion runs synchronously in-request (capped at 15 MB); production scale would offload large PDFs to a worker queue.
- **LLM-as-a-Judge in Evals:** The built-in eval harness uses deterministic keyword recall, file-citation matching, and abstention checks to stay fast and free-tier friendly; adding an optional LLM faithfulness grader is straightforward via `LLMProviderPort`.

---

## 6. How I Used AI Coding Tools

- **Workflow & Discipline:** Used AI assistance iteratively per architectural phase (monorepo & schemas -> ports -> adapters -> RAG orchestrator & tests -> React UI -> Docker/CI), verifying `npm run typecheck`, `npm test`, and `npm run build` after each milestone rather than generating an unverified codebase in one shot.
- **Do's:**
  - Define domain ports, Zod schemas, and invariants **first** so generated adapters conform to strict contracts.
  - Inspect generated integration code for subtle edge cases (e.g., `pdf-parse` ESM import quirk, Pinecone vector dimension mismatches, SSE stream framing, and log redaction).
  - Write deterministic Vitest suites using port-injected mocks before trusting end-to-end behavior.
- **Don'ts:**
  - Never let an AI tool hardcode a single provider, model string, or secret into business logic.
  - Never copy raw LLM-generated README prose without grounding every architectural claim, trade-off, and command in what was actually built and verified.

---

## 7. What I Would Improve Next With More Time

1. **PostgreSQL (`MetadataStore`) + `pgvector` Adapter + Redis (`CachePort`)** inside `docker-compose.yml` for full horizontal scalability.
2. **True LLM-as-a-Judge & Ragas-style Faithfulness Metrics** alongside deterministic eval assertions.
3. **PDF Page/Coordinate Citations & Audio Whisper Transcription** (Groq Whisper API fits naturally into `ParserRegistry` for `.mp3`/`.wav`/`.m4a` meeting recordings).
4. **MCP Server Exposure:** Expose `nexus_ingest` and `nexus_query` as Model Context Protocol tools so external coding/IDE agents can query workspaces directly.

---

## 8. Screenshots & Demo

_Add screenshots of the Workbench UI, Engine Config drawer, Telemetry trace, and Eval scorecard here after running live with your Groq / Gemini / Pinecone keys, along with your Loom walkthrough link._
