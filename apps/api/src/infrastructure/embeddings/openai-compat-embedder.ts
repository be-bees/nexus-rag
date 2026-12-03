import type { EmbeddingConfig } from '@nexus-rag/shared';
import type { EmbeddingProviderPort, EmbeddingResult } from '../../domain/ports/embedding.port.js';

interface OpenAIEmbedResponse {
  data?: Array<{ embedding: number[]; index: number }>;
  model?: string;
}

export class OpenAICompatibleEmbedder implements EmbeddingProviderPort {
  readonly id = 'openai-compat' as const;

  async embed(texts: string[], config: EmbeddingConfig): Promise<EmbeddingResult> {
    const apiKey = config.apiKey?.trim();
    if (!apiKey) {
      throw new Error('Missing API key for OpenAI-compatible embeddings.');
    }

    const baseUrl = (config.baseUrl?.trim() || 'https://api.openai.com/v1').replace(/\/+$/, '');
    const response = await fetch(`${baseUrl}/embeddings`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        model: config.model,
        input: texts,
        ...(config.dimensions ? { dimensions: config.dimensions } : {}),
      }),
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`Embedding API error (${response.status}): ${errorText.slice(0, 400)}`);
    }

    const data = (await response.json()) as OpenAIEmbedResponse;
    const sorted = [...(data.data ?? [])].sort((a, b) => a.index - b.index);
    const vectors = sorted.map((d) => d.embedding);
    const dimensions = vectors[0]?.length ?? config.dimensions ?? 1536;

    return {
      vectors,
      dimensions,
      modelUsed: data.model ?? config.model,
    };
  }
}
