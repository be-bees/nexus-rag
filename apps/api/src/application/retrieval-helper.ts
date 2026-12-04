import type { RuntimePipelineConfig } from '@nexus-rag/shared';
import type { CachePort } from '../domain/ports/cache.port.js';
import type { VectorSearchHit } from '../domain/ports/vector-store.port.js';
import { EmbeddingProviderRegistry } from '../infrastructure/embeddings/embedding-registry.js';
import { VectorStoreRegistry } from '../infrastructure/vectorstores/vector-store-registry.js';
import { embedWithFallback } from './embed-with-fallback.js';

export interface RetrievalExecutionOutput {
  hits: VectorSearchHit[];
  embeddingMs: number;
  retrievalMs: number;
  embeddingProviderUsed: RuntimePipelineConfig['embedding']['provider'];
  embeddingModelUsed: string;
  fallbackReason?: string;
}

/**
 * Shared embedding + vector/hybrid search helper reused by both the
 * `search_knowledge_base` agent tool and fast single-pass RAG.
 */
export async function executeHybridSearch(params: {
  workspaceId: string;
  queryText: string;
  topK: number;
  filenameFilter?: string;
  config: RuntimePipelineConfig;
  embeddings: EmbeddingProviderRegistry;
  vectorStores: VectorStoreRegistry;
  cache: CachePort;
}): Promise<RetrievalExecutionOutput> {
  const { workspaceId, queryText, topK, filenameFilter, config, embeddings, vectorStores, cache } =
    params;

  let embeddingMs = 0;
  let queryVector: number[] | undefined;
  let embeddingDimensions: number | undefined;
  let embeddingProviderUsed = config.embedding.provider;
  let embeddingModelUsed = config.embedding.model;
  let fallbackReason: string | undefined;

  if (config.retrieval.mode !== 'bm25') {
    const embStart = performance.now();
    const embCacheKey = `emb:q:${config.embedding.provider}:${config.embedding.model}:${config.embedding.dimensions ?? 'auto'}:${queryText}`;
    const cachedVec = config.cache.enabled
      ? await cache.get<number[]>(embCacheKey)
      : undefined;

    if (cachedVec && cachedVec.length > 0) {
      queryVector = cachedVec;
      embeddingDimensions = cachedVec.length;
    } else {
      const embRes = await embedWithFallback(embeddings, [queryText], config.embedding);
      queryVector = embRes.vectors[0];
      embeddingDimensions = embRes.dimensions;
      embeddingProviderUsed = embRes.providerUsed;
      embeddingModelUsed = embRes.modelUsed;
      fallbackReason = embRes.fallbackReason;
      if (config.cache.enabled && queryVector) {
        await cache.set(embCacheKey, queryVector, config.cache.ttlSeconds);
      }
    }
    embeddingMs = Math.round(performance.now() - embStart);
  }

  const retStart = performance.now();
  const store = vectorStores.get(config.vectorStore.provider);
  const fetchTopK = filenameFilter ? Math.min(20, topK * 3) : topK;
  let hits = await store.search(
    {
      workspaceId,
      queryText,
      queryVector,
      embeddingModel: embeddingModelUsed,
      embeddingDimensions,
      topK: fetchTopK,
      mode: config.retrieval.mode,
      minScore: config.retrieval.minScore,
    },
    config.vectorStore
  );

  if (filenameFilter?.trim()) {
    const needle = filenameFilter.trim().toLowerCase();
    hits = hits.filter((h) => h.chunk.filename.toLowerCase().includes(needle)).slice(0, topK);
  }

  const retrievalMs = Math.round(performance.now() - retStart);
  return {
    hits,
    embeddingMs,
    retrievalMs,
    embeddingProviderUsed,
    embeddingModelUsed,
    fallbackReason,
  };
}
