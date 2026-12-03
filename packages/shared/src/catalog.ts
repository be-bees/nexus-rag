import type {
  ChunkingStrategyId,
  EmbeddingProviderId,
  LLMProviderId,
  RetrievalMode,
  VectorStoreId,
} from './schemas.js';

export interface ProviderPreset<TId extends string> {
  id: TId;
  label: string;
  description: string;
  requiresApiKey: boolean;
  supportsCustomBaseUrl: boolean;
  defaultBaseUrl?: string;
  suggestedModels: string[];
  notes?: string;
}

/** Suggested LLM presets (users can always specify any custom model or OpenAI-compatible baseUrl). */
export const LLM_PROVIDER_CATALOG: ProviderPreset<LLMProviderId>[] = [
  {
    id: 'groq',
    label: 'Groq (Free Fast Inference)',
    description: 'Ultra-low-latency OpenAI-compatible API for Llama, Qwen, and Mixtral models.',
    requiresApiKey: true,
    supportsCustomBaseUrl: true,
    defaultBaseUrl: 'https://api.groq.com/openai/v1',
    suggestedModels: [
      'llama-3.1-8b-instant',
      'openai/gpt-oss-120b',
      'openai/gpt-oss-20b',
      'qwen/qwen3-32b',
      'llama-3.3-70b-versatile',
    ],
    notes: 'Free tier rate limits apply; response caching reduces repeat quota usage.',
  },
  {
    id: 'gemini',
    label: 'Google Gemini',
    description: 'Google AI Studio / Gemini API with generous free tier and large context windows.',
    requiresApiKey: true,
    supportsCustomBaseUrl: true,
    defaultBaseUrl: 'https://generativelanguage.googleapis.com/v1beta',
    suggestedModels: ['gemini-3.5-flash-lite', 'gemini-2.5-flash-lite', 'gemini-3.0-flash'],
  },
  {
    id: 'openai-compat',
    label: 'OpenAI / OpenRouter / Custom Compatible',
    description: 'Any OpenAI-format /v1/chat/completions endpoint (OpenAI, OpenRouter, Together, vLLM).',
    requiresApiKey: true,
    supportsCustomBaseUrl: true,
    defaultBaseUrl: 'https://api.openai.com/v1',
    suggestedModels: ['gpt-4o-mini', 'gpt-4.1-mini', 'gpt-4o'],
  },
  {
    id: 'anthropic',
    label: 'Anthropic Claude',
    description: 'Claude Messages API for strong reasoning and citation synthesis.',
    requiresApiKey: true,
    supportsCustomBaseUrl: true,
    defaultBaseUrl: 'https://api.anthropic.com/v1',
    suggestedModels: ['claude-3-5-sonnet-latest', 'claude-3-5-haiku-latest'],
  },
  {
    id: 'ollama',
    label: 'Ollama (Self-Hosted Local)',
    description: 'Run open-weight models locally without external API keys.',
    requiresApiKey: false,
    supportsCustomBaseUrl: true,
    defaultBaseUrl: 'http://localhost:11434',
    suggestedModels: ['llama3.2', 'qwen2.5:7b', 'mistral'],
  },
];

/** Suggested Embedding presets (decoupled from LLM so Groq LLM pairs cleanly with Gemini or Local Sparse). */
export const EMBEDDING_PROVIDER_CATALOG: ProviderPreset<EmbeddingProviderId>[] = [
  {
    id: 'gemini',
    label: 'Google Gemini Embeddings (Free Tier)',
    description: 'Dense semantic embeddings via Gemini API (configurable output dimensions, default 768).',
    requiresApiKey: true,
    supportsCustomBaseUrl: true,
    defaultBaseUrl: 'https://generativelanguage.googleapis.com/v1beta',
    suggestedModels: ['gemini-embedding-001'],
  },
  {
    id: 'local-sparse',
    label: 'Local Deterministic Sparse + BM25 (Zero Key)',
    description: 'Zero-dependency local hashed n-gram & TF-IDF vectorization; runs offline with $0 cost.',
    requiresApiKey: false,
    supportsCustomBaseUrl: false,
    suggestedModels: ['local-hash-tfidf-512'],
    notes: 'Ideal fallback when no embedding API key is configured.',
  },
  {
    id: 'openai-compat',
    label: 'OpenAI / Compatible Embeddings',
    description: 'Any /v1/embeddings endpoint.',
    requiresApiKey: true,
    supportsCustomBaseUrl: true,
    defaultBaseUrl: 'https://api.openai.com/v1',
    suggestedModels: ['text-embedding-3-small', 'text-embedding-3-large'],
  },
  {
    id: 'ollama',
    label: 'Ollama Local Embeddings',
    description: 'Local open-weight embedding models via Ollama.',
    requiresApiKey: false,
    supportsCustomBaseUrl: true,
    defaultBaseUrl: 'http://localhost:11434',
    suggestedModels: ['nomic-embed-text', 'mxbai-embed-large'],
  },
];

export const VECTOR_STORE_CATALOG: Array<{
  id: VectorStoreId;
  label: string;
  description: string;
}> = [
  {
    id: 'local',
    label: 'Local Hybrid Store (Persisted JSON + BM25)',
    description: 'Zero-setup local persistence supporting dense cosine + lexical BM25 hybrid retrieval.',
  },
  {
    id: 'pinecone',
    label: 'Pinecone Serverless Cloud Vector DB',
    description: 'Persistent cloud vector store with automatic namespace isolation and dimension safety checks.',
  },
];

export const CHUNKING_STRATEGY_CATALOG: Array<{
  id: ChunkingStrategyId;
  label: string;
  description: string;
}> = [
  {
    id: 'recursive',
    label: 'Recursive Paragraph / Sentence',
    description: 'General-purpose semantic boundary chunking with configurable overlap.',
  },
  {
    id: 'markdown',
    label: 'Markdown / Code Section-Aware',
    description: 'Preserves headings, fenced code blocks, and function/section boundaries.',
  },
  {
    id: 'transcript',
    label: 'Speaker & Timestamp Turn-Aware',
    description: 'Groups meeting dialogue turns while keeping speaker labels and timestamps intact.',
  },
];

export const RETRIEVAL_MODE_CATALOG: Array<{
  id: RetrievalMode;
  label: string;
  description: string;
}> = [
  {
    id: 'hybrid',
    label: 'Hybrid (BM25 + Vector RRF)',
    description: 'Combines exact keyword matching with semantic similarity via Reciprocal Rank Fusion.',
  },
  {
    id: 'vector',
    label: 'Dense Vector Similarity',
    description: 'Pure embedding cosine similarity retrieval.',
  },
  {
    id: 'bm25',
    label: 'Lexical BM25 Only',
    description: 'Fast keyword-based ranking without embedding calls.',
  },
];
