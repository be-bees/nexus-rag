import type { EmbeddingConfig } from '@nexus-rag/shared';
import type { EmbeddingProviderPort, EmbeddingResult } from '../../domain/ports/embedding.port.js';

interface OllamaEmbedResponse {
  embeddings?: number[][];
}

export class OllamaEmbedder implements EmbeddingProviderPort {
  readonly id = 'ollama' as const;

  async embed(texts: string[], config: EmbeddingConfig): Promise<EmbeddingResult> {
    const baseUrl = (config.baseUrl?.trim() || 'http://localhost:11434').replace(/\/+$/, '');
    const response = await fetch(`${baseUrl}/api/embed`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: config.model,
        input: texts,
      }),
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`Ollama embed error (${response.status}): ${errorText.slice(0, 400)}`);
    }

    const data = (await response.json()) as OllamaEmbedResponse;
    const vectors = data.embeddings ?? [];
    const dimensions = vectors[0]?.length ?? 768;

    return { vectors, dimensions, modelUsed: config.model };
  }
}
