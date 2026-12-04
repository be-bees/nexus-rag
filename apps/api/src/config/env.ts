import { z } from 'zod';
import {
  ChunkingStrategyIdSchema,
  EmbeddingProviderIdSchema,
  LLMProviderIdSchema,
  RetrievalModeSchema,
  RuntimePipelineConfigSchema,
  VectorStoreIdSchema,
  type RuntimePipelineConfig,
} from '@nexus-rag/shared';

const EnvSchema = z.object({
  PORT: z.coerce.number().int().positive().default(4000),
  HOST: z.string().default('0.0.0.0'),
  NODE_ENV: z.enum(['development', 'production', 'test']).default('development'),
  LOG_LEVEL: z.string().default('info'),
  SERVE_STATIC: z
    .string()
    .optional()
    .transform((v) => v === 'true' || v === '1'),
  CORS_ORIGINS: z.string().default('http://localhost:5173,http://localhost:4000'),
  DATA_DIR: z.string().default('./data'),

  DEFAULT_LLM_PROVIDER: LLMProviderIdSchema.default('groq'),
  DEFAULT_LLM_MODEL: z.string().default('llama-3.1-8b-instant'),
  DEFAULT_LLM_TEMPERATURE: z.coerce.number().min(0).max(2).default(0.2),
  DEFAULT_LLM_MAX_TOKENS: z.coerce.number().int().min(64).max(16384).default(1536),

  GROQ_API_KEY: z.string().optional(),
  GROQ_BASE_URL: z.string().default('https://api.groq.com/openai/v1'),

  GEMINI_API_KEY: z.string().optional(),
  GEMINI_BASE_URL: z.string().default('https://generativelanguage.googleapis.com/v1beta'),

  OPENAI_API_KEY: z.string().optional(),
  OPENAI_BASE_URL: z.string().default('https://api.openai.com/v1'),

  ANTHROPIC_API_KEY: z.string().optional(),
  ANTHROPIC_BASE_URL: z.string().default('https://api.anthropic.com/v1'),

  OLLAMA_BASE_URL: z.string().default('http://localhost:11434'),

  DEFAULT_EMBEDDING_PROVIDER: EmbeddingProviderIdSchema.default('gemini'),
  DEFAULT_EMBEDDING_MODEL: z.string().default('gemini-embedding-001'),

  DEFAULT_VECTOR_STORE: VectorStoreIdSchema.default('local'),
  PINECONE_API_KEY: z.string().optional(),
  PINECONE_INDEX_NAME: z.string().default('nexus-rag'),
  PINECONE_HOST: z.string().optional(),

  DEFAULT_CACHE_STORE: z.enum(['memory', 'redis']).default('memory'),
  CACHE_TTL_SECONDS: z.coerce.number().int().min(10).max(86400).default(1800),
  CACHE_MAX_ENTRIES: z.coerce.number().int().min(10).max(10000).default(500),
  REDIS_URL: z.string().optional(),

  DEFAULT_CHUNK_SIZE: z.coerce.number().int().min(200).max(4000).default(900),
  DEFAULT_CHUNK_OVERLAP: z.coerce.number().int().min(0).max(1000).default(150),
  DEFAULT_CHUNK_STRATEGY: ChunkingStrategyIdSchema.default('recursive'),
  DEFAULT_TOP_K: z.coerce.number().int().min(1).max(20).default(6),
  DEFAULT_RETRIEVAL_MODE: RetrievalModeSchema.default('hybrid'),
  STRICT_GROUNDING: z
    .string()
    .optional()
    .transform((v) => (v === undefined ? true : v !== 'false' && v !== '0')),

  /** Optional access passcode; when set, users must unlock the UI/API via /api/auth/login. */
  ACCESS_PASSCODE: z.string().optional(),
  /** Optional HMAC signing key for session cookies (derived deterministically if omitted). */
  SESSION_SECRET: z.string().optional(),
});

export type AppEnv = z.infer<typeof EnvSchema>;

export function loadAppEnv(raw: Record<string, string | undefined> = process.env): AppEnv {
  return EnvSchema.parse(raw);
}

/**
 * Builds the default RuntimePipelineConfig from environment variables.
 * Never embeds raw API keys into client-exposed snapshots.
 */
export function buildDefaultPipelineConfig(env: AppEnv): RuntimePipelineConfig {
  const hasGeminiKey = Boolean(env.GEMINI_API_KEY?.trim());
  const effectiveEmbeddingProvider =
    env.DEFAULT_EMBEDDING_PROVIDER === 'gemini' && !hasGeminiKey
      ? 'local-sparse'
      : env.DEFAULT_EMBEDDING_PROVIDER;

  const effectiveEmbeddingModel =
    effectiveEmbeddingProvider === 'local-sparse'
      ? 'local-hash-tfidf-512'
      : env.DEFAULT_EMBEDDING_MODEL;

  return RuntimePipelineConfigSchema.parse({
    llm: {
      provider: env.DEFAULT_LLM_PROVIDER,
      model: env.DEFAULT_LLM_MODEL,
      temperature: env.DEFAULT_LLM_TEMPERATURE,
      maxTokens: env.DEFAULT_LLM_MAX_TOKENS,
    },
    embedding: {
      provider: effectiveEmbeddingProvider,
      model: effectiveEmbeddingModel,
    },
    vectorStore: {
      provider: env.DEFAULT_VECTOR_STORE,
      pineconeIndexName: env.PINECONE_INDEX_NAME,
      pineconeHost: env.PINECONE_HOST || undefined,
    },
    cache: {
      provider: env.DEFAULT_CACHE_STORE,
      enabled: true,
      ttlSeconds: env.CACHE_TTL_SECONDS,
      bypassCache: false,
    },
    chunking: {
      strategy: env.DEFAULT_CHUNK_STRATEGY,
      chunkSize: env.DEFAULT_CHUNK_SIZE,
      chunkOverlap: env.DEFAULT_CHUNK_OVERLAP,
    },
    retrieval: {
      mode: env.DEFAULT_RETRIEVAL_MODE,
      topK: env.DEFAULT_TOP_K,
      minScore: 0,
      enableMultiStep: true,
      strictGrounding: env.STRICT_GROUNDING,
      enableInjectionGuard: true,
    },
  });
}

/**
 * Deep-merges per-request runtime overrides onto server defaults and hydrates
 * environment API keys only when the request did not supply an explicit override.
 */
export function resolveEffectiveConfig(
  env: AppEnv,
  override?: Partial<RuntimePipelineConfig>
): RuntimePipelineConfig {
  const defaults = buildDefaultPipelineConfig(env);
  const merged = RuntimePipelineConfigSchema.parse({
    llm: { ...defaults.llm, ...override?.llm },
    embedding: { ...defaults.embedding, ...override?.embedding },
    vectorStore: { ...defaults.vectorStore, ...override?.vectorStore },
    cache: { ...defaults.cache, ...override?.cache },
    chunking: { ...defaults.chunking, ...override?.chunking },
    retrieval: { ...defaults.retrieval, ...override?.retrieval },
  });

  // Hydrate LLM API key & base URL from env if not explicitly provided in request
  if (!merged.llm.apiKey) {
    if (merged.llm.provider === 'groq') merged.llm.apiKey = env.GROQ_API_KEY;
    else if (merged.llm.provider === 'gemini') merged.llm.apiKey = env.GEMINI_API_KEY;
    else if (merged.llm.provider === 'openai-compat') merged.llm.apiKey = env.OPENAI_API_KEY;
    else if (merged.llm.provider === 'anthropic') merged.llm.apiKey = env.ANTHROPIC_API_KEY;
  }
  if (!merged.llm.baseUrl) {
    if (merged.llm.provider === 'groq') merged.llm.baseUrl = env.GROQ_BASE_URL;
    else if (merged.llm.provider === 'gemini') merged.llm.baseUrl = env.GEMINI_BASE_URL;
    else if (merged.llm.provider === 'openai-compat') merged.llm.baseUrl = env.OPENAI_BASE_URL;
    else if (merged.llm.provider === 'anthropic') merged.llm.baseUrl = env.ANTHROPIC_BASE_URL;
    else if (merged.llm.provider === 'ollama') merged.llm.baseUrl = env.OLLAMA_BASE_URL;
  }

  // Hydrate Embedding API key & base URL from env
  if (!merged.embedding.apiKey) {
    if (merged.embedding.provider === 'gemini') merged.embedding.apiKey = env.GEMINI_API_KEY;
    else if (merged.embedding.provider === 'openai-compat') merged.embedding.apiKey = env.OPENAI_API_KEY;
  }
  if (!merged.embedding.baseUrl) {
    if (merged.embedding.provider === 'gemini') merged.embedding.baseUrl = env.GEMINI_BASE_URL;
    else if (merged.embedding.provider === 'openai-compat') merged.embedding.baseUrl = env.OPENAI_BASE_URL;
    else if (merged.embedding.provider === 'ollama') merged.embedding.baseUrl = env.OLLAMA_BASE_URL;
  }

  // Hydrate Pinecone credentials from env
  if (!merged.vectorStore.pineconeApiKey) {
    merged.vectorStore.pineconeApiKey = env.PINECONE_API_KEY;
  }
  if (!merged.vectorStore.pineconeHost) {
    merged.vectorStore.pineconeHost = env.PINECONE_HOST || undefined;
  }
  if (!merged.vectorStore.pineconeIndexName) {
    merged.vectorStore.pineconeIndexName = env.PINECONE_INDEX_NAME;
  }

  return merged;
}
