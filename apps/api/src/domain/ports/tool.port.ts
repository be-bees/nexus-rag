import type { RuntimePipelineConfig } from '@nexus-rag/shared';
import type { LLMToolSpec } from './llm.port.js';
import type { VectorSearchHit } from './vector-store.port.js';

export interface ToolExecutionContext {
  workspaceId: string;
  config: RuntimePipelineConfig;
  /** Shared hit accumulator so every tool retrieval automatically feeds final [S1]..[Sn] citations. */
  citedHits: Map<string, VectorSearchHit>;
  /** Tracks time spent in embedding & retrieval across tool calls for accurate Telemetry. */
  metrics: {
    embeddingMs: number;
    retrievalMs: number;
  };
}

export interface ToolExecutionResult {
  outputText: string;
  metadata?: Record<string, unknown>;
}

export interface AgentToolPort {
  readonly spec: LLMToolSpec;
  execute(args: Record<string, unknown>, ctx: ToolExecutionContext): Promise<ToolExecutionResult>;
}
