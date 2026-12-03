# Clinical Trials Knowledge Assistant — Pilot Architecture Brief

## 1. Objective
Deploy a grounded conversational assistant for medical affairs teams to query Phase III clinical protocol PDFs and safety advisories with verifiable inline citations.

## 2. Retrieval & Grounding Requirements
- **Hybrid Retrieval:** Protocol codes (e.g., `NCT-048912`) require exact lexical BM25 matching, while symptom/efficacy queries require dense semantic embeddings.
- **Strict Grounding:** Answers must cite exact source chunks (`[S1]`, `[S2]`) and abstain when protocol evidence is absent.
- **No Vendor Lock-in:** Support Groq for low-latency pilot demos, Gemini for free-tier embeddings, and Pinecone for persistent cloud vector storage.

## 3. Target Latency & Cost SLA
- Median end-to-end latency under 1,500 ms for cached or Groq-backed queries.
- Zero uncached re-embedding of identical chunks across uploads.
