import type { EmbeddingConfig, EmbeddingProviderId } from '@nexus-rag/shared';

export interface EmbeddingResult {
  vectors: number[][];
  dimensions: number;
  modelUsed: string;
}

export interface EmbeddingProviderPort {
  readonly id: EmbeddingProviderId;
  embed(texts: string[], config: EmbeddingConfig): Promise<EmbeddingResult>;
}
