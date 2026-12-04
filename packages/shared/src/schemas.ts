import { z } from 'zod';

/** Supported LLM provider identifiers (extensible via openai-compat custom endpoints). */
export const LLMProviderIdSchema = z.enum([
  'groq',
  'gemini',
  'openai-compat',
  'anthropic',
  'ollama',
]);
export type LLMProviderId = z.infer<typeof LLMProviderIdSchema>;

/** Supported Embedding provider identifiers. */
export const EmbeddingProviderIdSchema = z.enum([
  'gemini',
  'local-sparse',
  'openai-compat',
  'ollama',
]);
export type EmbeddingProviderId = z.infer<typeof EmbeddingProviderIdSchema>;

/** Supported Vector Store backend identifiers. */
export const VectorStoreIdSchema = z.enum(['local', 'pinecone']);
export type VectorStoreId = z.infer<typeof VectorStoreIdSchema>;

/** Supported Cache Store identifiers. */
export const CacheStoreIdSchema = z.enum(['memory', 'redis']);
export type CacheStoreId = z.infer<typeof CacheStoreIdSchema>;

/** Retrieval strategy modes. */
export const RetrievalModeSchema = z.enum(['hybrid', 'vector', 'bm25']);
export type RetrievalMode = z.infer<typeof RetrievalModeSchema>;

/** Pluggable chunking strategies. */
export const ChunkingStrategyIdSchema = z.enum(['recursive', 'markdown', 'transcript']);
export type ChunkingStrategyId = z.infer<typeof ChunkingStrategyIdSchema>;

export const LLMConfigSchema = z.object({
  provider: LLMProviderIdSchema.default('groq'),
  model: z.string().min(1).default('llama-3.1-8b-instant'),
  apiKey: z.string().optional(),
  baseUrl: z.string().optional(),
  temperature: z.number().min(0).max(2).default(0.2),
  maxTokens: z.number().int().min(64).max(16384).default(1536),
});
export type LLMConfig = z.infer<typeof LLMConfigSchema>;

export const EmbeddingConfigSchema = z.object({
  provider: EmbeddingProviderIdSchema.default('gemini'),
  model: z.string().min(1).default('gemini-embedding-001'),
  apiKey: z.string().optional(),
  baseUrl: z.string().optional(),
  dimensions: z.number().int().positive().optional(),
  autoFallbackToLocal: z.boolean().default(true),
});
export type EmbeddingConfig = z.infer<typeof EmbeddingConfigSchema>;

export const VectorStoreConfigSchema = z.object({
  provider: VectorStoreIdSchema.default('local'),
  pineconeApiKey: z.string().optional(),
  pineconeIndexName: z.string().optional(),
  pineconeHost: z.string().optional(),
  namespace: z.string().optional(),
});
export type VectorStoreConfig = z.infer<typeof VectorStoreConfigSchema>;

export const CacheConfigSchema = z.object({
  provider: CacheStoreIdSchema.default('memory'),
  enabled: z.boolean().default(true),
  ttlSeconds: z.number().int().min(10).max(86400).default(1800),
  bypassCache: z.boolean().default(false),
});
export type CacheConfig = z.infer<typeof CacheConfigSchema>;

export const ChunkingConfigSchema = z.object({
  strategy: ChunkingStrategyIdSchema.default('recursive'),
  chunkSize: z.number().int().min(200).max(4000).default(900),
  chunkOverlap: z.number().int().min(0).max(1000).default(150),
});
export type ChunkingConfig = z.infer<typeof ChunkingConfigSchema>;

export const ExecutionModeSchema = z.enum(['agentic', 'fast']);
export type ExecutionMode = z.infer<typeof ExecutionModeSchema>;

export const RetrievalConfigSchema = z.object({
  mode: RetrievalModeSchema.default('hybrid'),
  topK: z.number().int().min(1).max(20).default(6),
  minScore: z.number().min(0).max(1).default(0),
  executionMode: ExecutionModeSchema.default('agentic'),
  maxAgentSteps: z.number().int().min(1).max(8).default(4),
  enableVerifierAgent: z.boolean().default(true),
  enableMultiStep: z.boolean().default(true),
  strictGrounding: z.boolean().default(true),
  enableInjectionGuard: z.boolean().default(true),
});
export type RetrievalConfig = z.infer<typeof RetrievalConfigSchema>;

export const RuntimePipelineConfigSchema = z.object({
  llm: LLMConfigSchema.default({}),
  embedding: EmbeddingConfigSchema.default({}),
  vectorStore: VectorStoreConfigSchema.default({}),
  cache: CacheConfigSchema.default({}),
  chunking: ChunkingConfigSchema.default({}),
  retrieval: RetrievalConfigSchema.default({}),
});
export type RuntimePipelineConfig = z.infer<typeof RuntimePipelineConfigSchema>;

export const DomainProfileSchema = z.object({
  schemaVersion: z.literal('1.0').default('1.0'),
  id: z.string().min(1).max(64),
  name: z.string().min(1).max(80),
  description: z.string().min(1).max(300),
  systemPrompt: z.string().min(10).max(4000),
  defaultChunkingStrategy: ChunkingStrategyIdSchema.default('recursive'),
  defaultRetrievalMode: RetrievalModeSchema.default('hybrid'),
  suggestedPrompts: z.array(z.string()).default([]),
  isBuiltIn: z.boolean().default(false),
});
export type DomainProfile = z.infer<typeof DomainProfileSchema>;

export const WorkspaceSchema = z.object({
  id: z.string().min(1),
  name: z.string().min(1).max(80),
  profileId: z.string().min(1).default('general-docs'),
  createdAt: z.string(),
  documentCount: z.number().int().nonnegative().default(0),
  chunkCount: z.number().int().nonnegative().default(0),
});
export type Workspace = z.infer<typeof WorkspaceSchema>;

export const DocumentRecordSchema = z.object({
  id: z.string(),
  workspaceId: z.string(),
  filename: z.string(),
  mimeType: z.string(),
  byteSize: z.number().int().nonnegative(),
  chunkCount: z.number().int().nonnegative(),
  embeddingProvider: EmbeddingProviderIdSchema,
  embeddingModel: z.string(),
  embeddingDimensions: z.number().int().positive(),
  vectorStore: VectorStoreIdSchema,
  createdAt: z.string(),
});
export type DocumentRecord = z.infer<typeof DocumentRecordSchema>;

export const CitationSchema = z.object({
  ref: z.string(),
  chunkId: z.string(),
  documentId: z.string(),
  filename: z.string(),
  chunkIndex: z.number().int().nonnegative(),
  score: z.number(),
  vectorScore: z.number().optional(),
  bm25Score: z.number().optional(),
  excerpt: z.string(),
  metadata: z.record(z.unknown()).optional(),
});
export type Citation = z.infer<typeof CitationSchema>;

export const ChatMessageSchema = z.object({
  role: z.enum(['user', 'assistant']),
  content: z.string(),
});
export type ChatMessage = z.infer<typeof ChatMessageSchema>;

export const QueryRequestSchema = z.object({
  workspaceId: z.string().min(1),
  question: z.string().min(1).max(4000),
  profileId: z.string().optional(),
  history: z.array(ChatMessageSchema).max(12).default([]),
  config: RuntimePipelineConfigSchema.partial().optional(),
});
export type QueryRequest = z.infer<typeof QueryRequestSchema>;

export const AgentStepTraceSchema = z.object({
  step: z.string(),
  detail: z.string(),
  durationMs: z.number().nonnegative(),
  kind: z.enum(['guardrail', 'cache', 'tool_call', 'agent', 'retrieval', 'llm']).optional(),
  toolName: z.string().optional(),
  toolArgs: z.record(z.unknown()).optional(),
});
export type AgentStepTrace = z.infer<typeof AgentStepTraceSchema>;

export const TelemetryTraceSchema = z.object({
  requestId: z.string(),
  totalMs: z.number().nonnegative(),
  retrievalMs: z.number().nonnegative(),
  embeddingMs: z.number().nonnegative(),
  llmMs: z.number().nonnegative(),
  cacheHit: z.boolean(),
  llmProvider: LLMProviderIdSchema,
  llmModel: z.string(),
  embeddingProvider: EmbeddingProviderIdSchema,
  embeddingModel: z.string(),
  vectorStore: VectorStoreIdSchema,
  retrievalMode: RetrievalModeSchema,
  retrievedCount: z.number().int().nonnegative(),
  promptTokens: z.number().int().nonnegative().optional(),
  completionTokens: z.number().int().nonnegative().optional(),
  totalTokens: z.number().int().nonnegative().optional(),
  estimatedCostUsd: z.number().nonnegative().optional(),
  guardrailTriggered: z.boolean().default(false),
  guardrailReason: z.string().optional(),
  steps: z.array(AgentStepTraceSchema).default([]),
});
export type TelemetryTrace = z.infer<typeof TelemetryTraceSchema>;

export const QueryResponseSchema = z.object({
  answer: z.string(),
  citations: z.array(CitationSchema),
  telemetry: TelemetryTraceSchema,
});
export type QueryResponse = z.infer<typeof QueryResponseSchema>;

export const EvalCaseSchema = z.object({
  id: z.string().min(1),
  question: z.string().min(1),
  expectedKeywords: z.array(z.string()).default([]),
  expectedFilename: z.string().optional(),
  expectAbstention: z.boolean().default(false),
});
export type EvalCase = z.infer<typeof EvalCaseSchema>;

export const EvalRunRequestSchema = z.object({
  workspaceId: z.string().min(1),
  profileId: z.string().optional(),
  cases: z.array(EvalCaseSchema).min(1).max(20),
  config: RuntimePipelineConfigSchema.partial().optional(),
});
export type EvalRunRequest = z.infer<typeof EvalRunRequestSchema>;

export const EvalCaseResultSchema = z.object({
  id: z.string(),
  question: z.string(),
  passed: z.boolean(),
  keywordRecall: z.number().min(0).max(1),
  hasCitations: z.boolean(),
  matchedExpectedFile: z.boolean(),
  abstentionAccurate: z.boolean(),
  latencyMs: z.number().nonnegative(),
  answerPreview: z.string(),
  reason: z.string(),
});
export type EvalCaseResult = z.infer<typeof EvalCaseResultSchema>;

export const EvalSummarySchema = z.object({
  totalCases: z.number().int().nonnegative(),
  passedCases: z.number().int().nonnegative(),
  passRate: z.number().min(0).max(1),
  avgKeywordRecall: z.number().min(0).max(1),
  citationRate: z.number().min(0).max(1),
  avgLatencyMs: z.number().nonnegative(),
  results: z.array(EvalCaseResultSchema),
});
export type EvalSummary = z.infer<typeof EvalSummarySchema>;
