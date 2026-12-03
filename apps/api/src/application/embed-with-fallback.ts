import type { EmbeddingConfig, EmbeddingProviderId } from '@nexus-rag/shared';
import type { EmbeddingResult } from '../domain/ports/embedding.port.js';
import { EmbeddingProviderRegistry } from '../infrastructure/embeddings/embedding-registry.js';

export interface SafeEmbedResult extends EmbeddingResult {
  providerUsed: EmbeddingProviderId;
  fallbackReason?: string;
}

/**
 * Executes embeddings against the configured provider and optionally falls back
 * to deterministic local-sparse vectors if the external provider fails or lacks a key.
 */
export async function embedWithFallback(
  registry: EmbeddingProviderRegistry,
  texts: string[],
  config: EmbeddingConfig
): Promise<SafeEmbedResult> {
  const primary = registry.get(config.provider);
  try {
    const res = await primary.embed(texts, config);
    return { ...res, providerUsed: config.provider };
  } catch (err) {
    if (!config.autoFallbackToLocal || config.provider === 'local-sparse') {
      throw err;
    }
    const reason = err instanceof Error ? err.message : String(err);
    const fallback = registry.get('local-sparse');
    const res = await fallback.embed(texts, {
      provider: 'local-sparse',
      model: 'local-hash-tfidf-512',
      autoFallbackToLocal: false,
    });
    return {
      ...res,
      providerUsed: 'local-sparse',
      fallbackReason: reason,
    };
  }
}
