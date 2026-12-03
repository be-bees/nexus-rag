import type { EmbeddingConfig } from '@nexus-rag/shared';
import type { EmbeddingProviderPort, EmbeddingResult } from '../../domain/ports/embedding.port.js';

const DEFAULT_DIM = 512;

function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9_]+/g, ' ')
    .trim()
    .split(/\s+/)
    .filter((t) => t.length >= 2);
}

function fnv1a(str: string, seed = 2166136261): number {
  let hash = seed;
  for (let i = 0; i < str.length; i += 1) {
    hash ^= str.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

/**
 * Zero-dependency deterministic feature-hashing embedder over unigrams & bigrams.
 * Guarantees the RAG pipeline works offline or with only a Groq chat key.
 */
export class LocalSparseEmbedder implements EmbeddingProviderPort {
  readonly id = 'local-sparse' as const;

  async embed(texts: string[], config: EmbeddingConfig): Promise<EmbeddingResult> {
    const dim = config.dimensions ?? DEFAULT_DIM;
    const vectors = texts.map((text) => {
      const vec = new Array<number>(dim).fill(0);
      const tokens = tokenize(text);

      for (let i = 0; i < tokens.length; i += 1) {
        const tok = tokens[i]!;
        this.accumulate(vec, tok, 1.0, dim);
        if (i + 1 < tokens.length) {
          this.accumulate(vec, `${tok}_${tokens[i + 1]}`, 0.65, dim);
        }
      }

      // L2 normalize
      let normSq = 0;
      for (const v of vec) normSq += v * v;
      const norm = Math.sqrt(normSq);
      if (norm > 0) {
        for (let i = 0; i < vec.length; i += 1) {
          vec[i] = (vec[i] ?? 0) / norm;
        }
      }
      return vec;
    });

    return {
      vectors,
      dimensions: dim,
      modelUsed: config.model || `local-hash-tfidf-${dim}`,
    };
  }

  private accumulate(vec: number[], feature: string, weight: number, dim: number): void {
    const idx = fnv1a(feature, 2166136261) % dim;
    const sign = (fnv1a(feature, 16777619) & 1) === 0 ? 1 : -1;
    vec[idx] = (vec[idx] ?? 0) + sign * weight;
  }
}
