import type { ChunkingStrategyId, EvalCase } from '@nexus-rag/shared';

export interface BuiltInSampleDataset {
  id: string;
  title: string;
  profileId: string;
  filename: string;
  chunkingStrategy: ChunkingStrategyId;
  description: string;
  content: string;
  sampleQuestions: string[];
  sampleEvalCases: EvalCase[];
}

export const BUILT_IN_SAMPLES: BuiltInSampleDataset[] = [
  {
    id: 'clinical-brief',
    title: 'Clinical RAG Architecture Brief',
    profileId: 'general-docs',
    filename: 'clinical-rag-architecture.md',
    chunkingStrategy: 'markdown',
    description: 'Phase III clinical protocol RAG pilot brief with latency SLA & hybrid search specs.',
    content: [
      '# Clinical Trials Knowledge Assistant — Pilot Architecture Brief',
      '',
      '## 1. Objective',
      'Deploy a grounded conversational assistant for medical affairs teams to query Phase III clinical protocol PDFs (e.g., NCT-048912) and safety advisories with verifiable inline citations.',
      '',
      '## 2. Retrieval & Grounding Requirements',
      '- Hybrid Retrieval: Exact protocol identifiers (NCT-048912) require lexical BM25 matching, while symptom and efficacy queries require dense semantic embeddings.',
      '- Strict Grounding: Every factual claim must cite source chunks [S1], [S2] and abstain if protocol evidence is missing.',
      '- Provider Agnostic: Use Groq for low-latency pilot synthesis, Gemini for free-tier embeddings, and Pinecone for persistent cloud vectors.',
      '',
      '## 3. Target Latency & Cost SLA',
      '- Median end-to-end latency under 1500 ms for cached or Groq-backed queries.',
      '- Embedding deduplication cache prevents redundant embedding API calls across identical chunks.',
    ].join('\n'),
    sampleQuestions: [
      'Why does this clinical pilot require Hybrid Retrieval instead of vector-only search?',
      'What are the latency SLA and grounding requirements?',
    ],
    sampleEvalCases: [
      {
        id: 'clinical-hybrid',
        question: 'Why does protocol NCT-048912 require hybrid retrieval?',
        expectedKeywords: ['BM25', 'NCT-048912'],
        expectedFilename: 'clinical-rag-architecture.md',
        expectAbstention: false,
      },
      {
        id: 'clinical-abstention',
        question: 'What is the cafeteria lunch menu in Building 4?',
        expectedKeywords: [],
        expectAbstention: true,
      },
    ],
  },
  {
    id: 'meeting-sync',
    title: 'Sprint Sync Meeting Transcript',
    profileId: 'meeting-intel',
    filename: 'sprint-sync-transcript.txt',
    chunkingStrategy: 'transcript',
    description: 'Timestamped speaker transcript covering decisions, blockers, and action items.',
    content: [
      '[00:00] Priya (Product Lead): Thanks everyone for joining the sprint sync on the clinical RAG workbench.',
      '[00:18] Agathiyan (FDE): Quick update — the plug-and-play provider registry is live. Groq handles sub-second LLM synthesis, and Gemini handles dense vectors with a local-sparse fallback.',
      '[00:42] Dr. Rao (Clinical Advisor): Great. One strict requirement from compliance: if a protocol document does not contain an answer, the assistant must abstain instead of guessing.',
      '[01:05] Agathiyan (FDE): Agreed. Decision confirmed: strict grounding and prompt-injection guardrails are enabled by default.',
      '[01:22] Priya (Product Lead): What about cloud persistence on the free Render deployment tier?',
      '[01:35] Agathiyan (FDE): Action item for me — wire Pinecone serverless with pre-flight dimension validation by 5 PM today so container restarts never lose indexed vectors.',
    ].join('\n'),
    sampleQuestions: [
      'List all decisions confirmed and action items with owners and timestamps.',
      'What compliance requirement did Dr. Rao raise?',
    ],
    sampleEvalCases: [
      {
        id: 'meeting-action',
        question: 'Who owns the Pinecone serverless action item and by what time?',
        expectedKeywords: ['Agathiyan', 'Pinecone'],
        expectedFilename: 'sprint-sync-transcript.txt',
        expectAbstention: false,
      },
      {
        id: 'meeting-abstain',
        question: 'What Q4 revenue target was announced by the CFO?',
        expectedKeywords: [],
        expectAbstention: true,
      },
    ],
  },
  {
    id: 'career-fit',
    title: 'Resume vs Forward Deployed JD',
    profileId: 'career-intel',
    filename: 'candidate-and-jd-summary.md',
    chunkingStrategy: 'recursive',
    description: 'Sample candidate profile paired with AI FDE role requirements for gap & fit Q&A.',
    content: [
      '# Candidate Summary — Agathiyan N V',
      '- Experience: 5.3 years Full-Stack TypeScript (React, Angular 12-20, Node.js, Fastify/Express, PostgreSQL).',
      '- GenAI & Agentic AI: 1.5 years building LLM API integrations, RAG workflows, LangChain, FlowiseAI, and rapid customer POCs.',
      '- Architecture Strengths: Clean Hexagonal Architecture, SOLID, 12-factor config, Docker, and structured observability.',
      '',
      '# Target Role — AI Forward Deployed Engineer (Newpage Solutions)',
      '- Core Stack: TypeScript or Python, React/Next.js, Fastify/FastAPI, Clean Architecture, OOP, SOLID.',
      '- AI & RAG: Multi-step agents, MCP connectors, frontier & self-hosted LLMs, Pinecone/pgvector, hybrid BM25 + vector retrieval.',
      '- Production Rigor: Hands-on eval harnesses, TDD, structured logging, secret redaction, Docker/CI/CD.',
    ].join('\n'),
    sampleQuestions: [
      'How does the candidate align with the Forward Deployed Engineer requirements?',
      'Which areas should the candidate highlight or deepen for the technical interview?',
    ],
    sampleEvalCases: [
      {
        id: 'career-match',
        question: 'What TypeScript and GenAI experience does the candidate bring?',
        expectedKeywords: ['TypeScript', 'RAG'],
        expectedFilename: 'candidate-and-jd-summary.md',
        expectAbstention: false,
      },
    ],
  },
];
