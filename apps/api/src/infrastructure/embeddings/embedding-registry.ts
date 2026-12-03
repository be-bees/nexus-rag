import type { EmbeddingProviderId } from '@nexus-rag/shared';
import type { EmbeddingProviderPort } from '../../domain/ports/embedding.port.js';
import { GeminiEmbedder } from './gemini-embedder.js';
import { LocalSparseEmbedder } from './local-sparse-embedder.js';
import { OllamaEmbedder } from './ollama-embedder.js';
import { OpenAICompatibleEmbedder } from './openai-compat-embedder.js';

export class EmbeddingProviderRegistry {
  private readonly providers = new Map<EmbeddingProviderId, EmbeddingProviderPort>();

  constructor() {
    this.register(new GeminiEmbedder());
    this.register(new LocalSparseEmbedder());
    this.register(new OpenAICompatibleEmbedder());
    this.register(new OllamaEmbedder());
  }

  register(provider: EmbeddingProviderPort): void {
    this.providers.set(provider.id, provider);
  }

  get(id: EmbeddingProviderId): EmbeddingProviderPort {
    const provider = this.providers.get(id);
    if (!provider) {
      throw new Error(`Unsupported embedding provider "${id}"`);
    }
    return provider;
  }
}
