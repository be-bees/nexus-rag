import type { RetrievalMode, VectorStoreConfig, VectorStoreId } from '@nexus-rag/shared';

export interface StoredChunk {
  id: string;
  workspaceId: string;
  documentId: string;
  filename: string;
  chunkIndex: number;
  text: string;
  embedding: number[];
  embeddingModel: string;
  embeddingDimensions: number;
  metadata?: Record<string, unknown>;
}

export interface VectorSearchQuery {
  workspaceId: string;
  queryText: string;
  queryVector?: number[];
  embeddingModel?: string;
  embeddingDimensions?: number;
  topK: number;
  mode: RetrievalMode;
  minScore?: number;
}

export interface VectorSearchHit {
  chunk: StoredChunk;
  score: number;
  vectorScore?: number;
  bm25Score?: number;
}

export interface VectorStoreStats {
  provider: VectorStoreId;
  totalVectors: number;
  dimensions?: number;
  details?: string;
}

export interface VectorStorePort {
  readonly id: VectorStoreId;
  upsert(chunks: StoredChunk[], config: VectorStoreConfig): Promise<void>;
  search(query: VectorSearchQuery, config: VectorStoreConfig): Promise<VectorSearchHit[]>;
  deleteDocument(workspaceId: string, documentId: string, config: VectorStoreConfig): Promise<void>;
  deleteWorkspace(workspaceId: string, config: VectorStoreConfig): Promise<void>;
  getStats(workspaceId: string, config: VectorStoreConfig): Promise<VectorStoreStats>;
}
