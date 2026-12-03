import fs from 'node:fs/promises';
import path from 'node:path';
import type { VectorStoreConfig } from '@nexus-rag/shared';
import type {
  StoredChunk,
  VectorSearchHit,
  VectorSearchQuery,
  VectorStorePort,
  VectorStoreStats,
} from '../../domain/ports/vector-store.port.js';
import { cosineSimilarity, fuseHybridRrf, scoreBm25 } from './scoring.js';

interface PersistedIndex {
  schemaVersion: '1.0';
  chunks: StoredChunk[];
}

/**
 * Zero-dependency persisted local hybrid vector store (Cosine + BM25 + RRF).
 * Enforces embedding dimension compatibility per chunk so switching embedding
 * models never crashes cosine similarity calculations.
 */
export class LocalHybridVectorStore implements VectorStorePort {
  readonly id = 'local' as const;
  private chunks: StoredChunk[] = [];
  private loaded = false;
  private readonly filePath: string;

  constructor(dataDir: string) {
    this.filePath = path.join(dataDir, 'vectors.json');
  }

  private async ensureLoaded(): Promise<void> {
    if (this.loaded) return;
    try {
      const raw = await fs.readFile(this.filePath, 'utf8');
      const parsed = JSON.parse(raw) as PersistedIndex;
      this.chunks = Array.isArray(parsed.chunks) ? parsed.chunks : [];
    } catch {
      this.chunks = [];
    }
    this.loaded = true;
  }

  private async persist(): Promise<void> {
    await fs.mkdir(path.dirname(this.filePath), { recursive: true });
    const payload: PersistedIndex = { schemaVersion: '1.0', chunks: this.chunks };
    await fs.writeFile(this.filePath, JSON.stringify(payload), 'utf8');
  }

  async upsert(newChunks: StoredChunk[]): Promise<void> {
    await this.ensureLoaded();
    const byId = new Map(this.chunks.map((c) => [c.id, c]));
    for (const chunk of newChunks) {
      byId.set(chunk.id, chunk);
    }
    this.chunks = Array.from(byId.values());
    await this.persist();
  }

  async search(query: VectorSearchQuery): Promise<VectorSearchHit[]> {
    await this.ensureLoaded();
    const workspaceChunks = this.chunks.filter((c) => c.workspaceId === query.workspaceId);
    if (workspaceChunks.length === 0) return [];

    if (query.mode === 'bm25') {
      const bm25Scores = scoreBm25(query.queryText, workspaceChunks);
      return workspaceChunks
        .map((chunk) => ({
          chunk,
          score: Number((bm25Scores.get(chunk.id) ?? 0).toFixed(4)),
          bm25Score: Number((bm25Scores.get(chunk.id) ?? 0).toFixed(4)),
        }))
        .filter((h) => h.score > (query.minScore ?? 0))
        .sort((a, b) => b.score - a.score)
        .slice(0, query.topK);
    }

    const qVec = query.queryVector ?? [];
    const compatibleVectorChunks = workspaceChunks.filter(
      (c) =>
        qVec.length > 0 &&
        c.embeddingDimensions === qVec.length &&
        (!query.embeddingModel || c.embeddingModel === query.embeddingModel)
    );

    const vectorScores = new Map<string, number>();
    for (const chunk of compatibleVectorChunks) {
      const sim = Math.max(0, cosineSimilarity(qVec, chunk.embedding));
      vectorScores.set(chunk.id, sim);
    }

    if (query.mode === 'vector') {
      return compatibleVectorChunks
        .map((chunk) => {
          const score = Number((vectorScores.get(chunk.id) ?? 0).toFixed(4));
          return { chunk, score, vectorScore: score };
        })
        .filter((h) => h.score >= (query.minScore ?? 0))
        .sort((a, b) => b.score - a.score)
        .slice(0, query.topK);
    }

    // Hybrid mode: combines compatible dense vectors + lexical BM25 across all workspace chunks
    const bm25Scores = scoreBm25(query.queryText, workspaceChunks);
    return fuseHybridRrf(
      workspaceChunks,
      vectorScores,
      bm25Scores,
      query.topK,
      query.minScore ?? 0
    );
  }

  async deleteDocument(workspaceId: string, documentId: string): Promise<void> {
    await this.ensureLoaded();
    this.chunks = this.chunks.filter(
      (c) => !(c.workspaceId === workspaceId && c.documentId === documentId)
    );
    await this.persist();
  }

  async deleteWorkspace(workspaceId: string): Promise<void> {
    await this.ensureLoaded();
    this.chunks = this.chunks.filter((c) => c.workspaceId !== workspaceId);
    await this.persist();
  }

  async getStats(workspaceId: string, _config: VectorStoreConfig): Promise<VectorStoreStats> {
    await this.ensureLoaded();
    const wsChunks = this.chunks.filter((c) => c.workspaceId === workspaceId);
    return {
      provider: this.id,
      totalVectors: wsChunks.length,
      dimensions: wsChunks[0]?.embeddingDimensions,
      details: 'Persisted local JSON index with BM25 + Cosine RRF',
    };
  }

  /** Helper used by Pinecone hybrid fallback to access raw workspace chunks for BM25 if present. */
  async getWorkspaceChunks(workspaceId: string): Promise<StoredChunk[]> {
    await this.ensureLoaded();
    return this.chunks.filter((c) => c.workspaceId === workspaceId);
  }
}
