import type { ChunkingConfig, ChunkingStrategyId } from '@nexus-rag/shared';

export interface TextChunk {
  index: number;
  text: string;
  metadata: Record<string, unknown>;
}

export interface ChunkingStrategyPort {
  readonly id: ChunkingStrategyId;
  chunk(text: string, config: ChunkingConfig, baseMetadata?: Record<string, unknown>): TextChunk[];
}
