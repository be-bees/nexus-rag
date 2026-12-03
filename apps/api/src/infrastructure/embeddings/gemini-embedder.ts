import type { EmbeddingConfig } from '@nexus-rag/shared';
import type { EmbeddingProviderPort, EmbeddingResult } from '../../domain/ports/embedding.port.js';

interface GeminiBatchEmbedResponse {
  embeddings?: Array<{ values?: number[] }>;
}

export class GeminiEmbedder implements EmbeddingProviderPort {
  readonly id = 'gemini' as const;

  async embed(texts: string[], config: EmbeddingConfig): Promise<EmbeddingResult> {
    const apiKey = config.apiKey?.trim();
    if (!apiKey) {
      throw new Error(
        'Missing GEMINI_API_KEY for Gemini embeddings. Provide a Gemini API key or switch Embedding Provider to "local-sparse".'
      );
    }

    const baseUrl = (
      config.baseUrl?.trim() || 'https://generativelanguage.googleapis.com/v1beta'
    ).replace(/\/+$/, '');
    const requestedModel = config.model.replace(/^models\//, '');
    // Backward compatibility: text-embedding-004 was retired in Gemini v1beta; upgrade transparently.
    const model =
      requestedModel === 'text-embedding-004' ? 'gemini-embedding-001' : requestedModel;
    const endpoint = `${baseUrl}/models/${encodeURIComponent(model)}:batchEmbedContents?key=${encodeURIComponent(apiKey)}`;

    const vectors: number[][] = [];
    const batchSize = 50;

    for (let i = 0; i < texts.length; i += batchSize) {
      const batch = texts.slice(i, i + batchSize);
      const requests = batch.map((text) => ({
        model: `models/${model}`,
        content: { parts: [{ text }] },
        ...(config.dimensions ? { outputDimensionality: config.dimensions } : {}),
      }));

      const response = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ requests }),
      });

      if (!response.ok) {
        const errorText = await response.text();
        throw new Error(`Gemini embedding error (${response.status}): ${errorText.slice(0, 400)}`);
      }

      const data = (await response.json()) as GeminiBatchEmbedResponse;
      for (const item of data.embeddings ?? []) {
        vectors.push(item.values ?? []);
      }
    }

    const dimensions = vectors[0]?.length ?? config.dimensions ?? 768;
    return { vectors, dimensions, modelUsed: model };
  }
}
