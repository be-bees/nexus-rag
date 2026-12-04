import type { VectorStoreConfig } from '@nexus-rag/shared';
import type {
  StoredChunk,
  VectorSearchHit,
  VectorSearchQuery,
  VectorStorePort,
  VectorStoreStats,
} from '../../domain/ports/vector-store.port.js';
import { LocalHybridVectorStore } from './local-hybrid-store.js';
import { fuseHybridRrf, scoreBm25 } from './scoring.js';

interface PineconeIndexDescribeResponse {
  name?: string;
  host?: string;
  dimension?: number;
  metric?: string;
  schema?: unknown;
}

interface PineconeIndexListResponse {
  indexes?: PineconeIndexDescribeResponse[];
}

export interface PineconeIndexSummary {
  name: string;
  host: string;
  dimension?: number;
  metric?: string;
  hasSchema?: boolean;
}

export async function listPineconeIndexes(apiKey: string): Promise<PineconeIndexSummary[]> {
  const key = apiKey.trim();
  if (!key) return [];
  const res = await fetch('https://api.pinecone.io/indexes', {
    headers: { 'Api-Key': key },
    signal: AbortSignal.timeout(6000),
  });
  if (!res.ok) {
    const body = await res.text();
    throw new Error(`Pinecone list indexes error (${res.status}): ${body.slice(0, 300)}`);
  }
  const data = (await res.json()) as PineconeIndexListResponse;
  return (data.indexes ?? [])
    .filter((i): i is Required<Pick<PineconeIndexDescribeResponse, 'name' | 'host'>> & PineconeIndexDescribeResponse =>
      Boolean(i.name && i.host)
    )
    .map((i) => ({
      name: i.name,
      host: i.host,
      dimension: i.dimension,
      metric: i.metric,
      hasSchema: Boolean(i.schema) || i.dimension === undefined,
    }));
}

export async function createPineconeServerlessIndex(
  apiKey: string,
  name: string,
  dimension: number
): Promise<PineconeIndexSummary> {
  const res = await fetch('https://api.pinecone.io/indexes', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Api-Key': apiKey.trim(),
    },
    body: JSON.stringify({
      name: name.trim(),
      dimension,
      metric: 'cosine',
      spec: {
        serverless: {
          cloud: 'aws',
          region: 'us-east-1',
        },
      },
    }),
  });
  if (!res.ok) {
    const body = await res.text();
    throw new Error(`Failed to create Pinecone index "${name}" (${res.status}): ${body.slice(0, 350)}`);
  }
  const data = (await res.json()) as PineconeIndexDescribeResponse;
  return {
    name: data.name ?? name.trim(),
    host: data.host ?? '',
    dimension: data.dimension ?? dimension,
    metric: data.metric ?? 'cosine',
  };
}

interface PineconeQueryMatch {
  id: string;
  score?: number;
  metadata?: {
    workspaceId?: string;
    documentId?: string;
    filename?: string;
    chunkIndex?: number;
    text?: string;
    embeddingModel?: string;
    embeddingDimensions?: number;
  };
}

interface PineconeQueryResponse {
  matches?: PineconeQueryMatch[];
}

interface PineconeStatsResponse {
  dimension?: number;
  totalVectorCount?: number;
  namespaces?: Record<string, { vectorCount?: number }>;
}

/**
 * Pinecone Serverless REST adapter implementing VectorStorePort.
 * Features:
 * - Dynamic host resolution from index name if PINECONE_HOST is omitted.
 * - Pre-flight dimension validation (backward & cross-model safety).
 * - Hybrid BM25 + Pinecone Dense RRF fusion when local mirror chunks are available.
 */
export class PineconeVectorStore implements VectorStorePort {
  readonly id = 'pinecone' as const;
  private readonly hostCache = new Map<string, { host: string; dimension?: number }>();

  constructor(private readonly bm25Mirror?: LocalHybridVectorStore) {}

  private async resolveIndex(
    config: VectorStoreConfig
  ): Promise<{ apiKey: string; host: string; dimension?: number }> {
    const apiKey = config.pineconeApiKey?.trim();
    if (!apiKey) {
      throw new Error(
        'Missing Pinecone API key. Add PINECONE_API_KEY in .env or enter it in the Engine Config drawer.'
      );
    }

    const explicitHost = config.pineconeHost?.trim().replace(/^https?:\/\//, '').replace(/\/+$/, '');
    if (explicitHost) {
      return { apiKey, host: explicitHost };
    }

    const indexName = config.pineconeIndexName?.trim();
    if (!indexName) {
      throw new Error('Provide either a Pinecone Index Name or Pinecone Host URL.');
    }

    const cacheKey = `${apiKey.slice(-6)}:${indexName}`;
    const cached = this.hostCache.get(cacheKey);
    if (cached) {
      return { apiKey, host: cached.host, dimension: cached.dimension };
    }

    const res = await fetch(`https://api.pinecone.io/indexes/${encodeURIComponent(indexName)}`, {
      headers: { 'Api-Key': apiKey },
    });
    if (!res.ok) {
      const body = await res.text();
      if (res.status === 404) {
        const available = await listPineconeIndexes(apiKey).catch(() => []);
        const hint =
          available.length > 0
            ? `Available indexes on your key: ${available.map((i) => `${i.name} (${i.dimension ?? '?'}d)`).join(', ')}.`
            : 'No indexes exist yet on your Pinecone key — click "Fetch Indexes" or "Create Index" in the Engine drawer.';
        throw new Error(`Pinecone index "${indexName}" not found (404). ${hint}`);
      }
      throw new Error(`Failed to resolve Pinecone index "${indexName}" (${res.status}): ${body.slice(0, 300)}`);
    }

    const data = (await res.json()) as PineconeIndexDescribeResponse;
    if (data.schema || data.dimension === undefined) {
      throw new Error(
        `Pinecone index "${indexName}" uses a Document Schema (Pinecone 2026-07 Documents API), which does not accept BYO embeddings. Enter a fresh index name (e.g. "nexus-rag") and click "Create 768d Index" in the Engine drawer to create a Standard Vector Index.`
      );
    }
    if (!data.host) {
      throw new Error(`Pinecone index "${indexName}" did not return a host endpoint.`);
    }

    this.hostCache.set(cacheKey, { host: data.host, dimension: data.dimension });
    return { apiKey, host: data.host, dimension: data.dimension };
  }

  private namespaceFor(workspaceId: string, config: VectorStoreConfig): string {
    return config.namespace?.trim() || workspaceId;
  }

  async upsert(chunks: StoredChunk[], config: VectorStoreConfig): Promise<void> {
    if (chunks.length === 0) return;
    const { apiKey, host, dimension } = await this.resolveIndex(config);
    const chunkDim = chunks[0]!.embeddingDimensions;

    if (dimension !== undefined && dimension !== chunkDim) {
      throw new Error(
        `Embedding dimension mismatch: Pinecone index expects ${dimension} dimensions, but active embedding model produced ${chunkDim}. Switch embedding model/dimensions or choose Local Hybrid Store.`
      );
    }

    const namespace = this.namespaceFor(chunks[0]!.workspaceId, config);
    const batchSize = 50;

    for (let i = 0; i < chunks.length; i += batchSize) {
      const batch = chunks.slice(i, i + batchSize);
      const vectors = batch.map((c) => ({
        id: c.id,
        values: c.embedding,
        metadata: {
          workspaceId: c.workspaceId,
          documentId: c.documentId,
          filename: c.filename,
          chunkIndex: c.chunkIndex,
          text: c.text.slice(0, 35000),
          embeddingModel: c.embeddingModel,
          embeddingDimensions: c.embeddingDimensions,
        },
      }));

      const res = await fetch(`https://${host}/vectors/upsert`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Api-Key': apiKey,
        },
        body: JSON.stringify({ vectors, namespace }),
      });

      if (!res.ok) {
        const body = await res.text();
        throw new Error(`Pinecone upsert error (${res.status}): ${body.slice(0, 400)}`);
      }
    }

    // Mirror chunks locally (without blocking cloud success) to support BM25 lexical fusion
    if (this.bm25Mirror) {
      await this.bm25Mirror.upsert(chunks).catch(() => undefined);
    }
  }

  async search(query: VectorSearchQuery, config: VectorStoreConfig): Promise<VectorSearchHit[]> {
    if (query.mode === 'bm25' && this.bm25Mirror) {
      return this.bm25Mirror.search(query);
    }

    const qVec = query.queryVector;
    if (!qVec || qVec.length === 0) {
      throw new Error('Pinecone vector search requires a non-empty query embedding.');
    }

    const { apiKey, host, dimension } = await this.resolveIndex(config);
    if (dimension !== undefined && dimension !== qVec.length) {
      throw new Error(
        `Query dimension mismatch: Pinecone index expects ${dimension} dims, active embedding model produced ${qVec.length}.`
      );
    }

    const namespace = this.namespaceFor(query.workspaceId, config);
    const res = await fetch(`https://${host}/query`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Api-Key': apiKey,
      },
      body: JSON.stringify({
        namespace,
        vector: qVec,
        topK: query.topK * 2,
        includeMetadata: true,
      }),
    });

    if (!res.ok) {
      const body = await res.text();
      throw new Error(`Pinecone query error (${res.status}): ${body.slice(0, 400)}`);
    }

    const data = (await res.json()) as PineconeQueryResponse;
    const pineconeChunks: StoredChunk[] = [];
    const vectorScores = new Map<string, number>();

    for (const match of data.matches ?? []) {
      const meta = match.metadata;
      if (!meta?.text) continue;
      const chunk: StoredChunk = {
        id: match.id,
        workspaceId: meta.workspaceId ?? query.workspaceId,
        documentId: meta.documentId ?? 'unknown',
        filename: meta.filename ?? 'unknown',
        chunkIndex: meta.chunkIndex ?? 0,
        text: meta.text,
        embedding: [],
        embeddingModel: meta.embeddingModel ?? query.embeddingModel ?? 'pinecone',
        embeddingDimensions: meta.embeddingDimensions ?? qVec.length,
      };
      pineconeChunks.push(chunk);
      vectorScores.set(chunk.id, Math.max(0, match.score ?? 0));
    }

    if (query.mode === 'vector' || pineconeChunks.length === 0) {
      return pineconeChunks
        .map((chunk) => {
          const score = Number((vectorScores.get(chunk.id) ?? 0).toFixed(4));
          return { chunk, score, vectorScore: score };
        })
        .filter((h) => h.score >= (query.minScore ?? 0))
        .slice(0, query.topK);
    }

    const mirrorChunks = this.bm25Mirror
      ? await this.bm25Mirror.getWorkspaceChunks(query.workspaceId)
      : [];
    const mergedMap = new Map<string, StoredChunk>();
    for (const c of mirrorChunks) mergedMap.set(c.id, c);
    for (const c of pineconeChunks) mergedMap.set(c.id, c);

    const combinedChunks = Array.from(mergedMap.values());
    const bm25Scores = scoreBm25(query.queryText, combinedChunks);
    return fuseHybridRrf(
      combinedChunks,
      vectorScores,
      bm25Scores,
      query.topK,
      query.minScore ?? 0
    );
  }

  async deleteDocument(
    workspaceId: string,
    documentId: string,
    config: VectorStoreConfig
  ): Promise<void> {
    const { apiKey, host } = await this.resolveIndex(config);
    const namespace = this.namespaceFor(workspaceId, config);
    await fetch(`https://${host}/vectors/delete`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Api-Key': apiKey },
      body: JSON.stringify({
        namespace,
        filter: { documentId: { $eq: documentId } },
      }),
    });
    if (this.bm25Mirror) {
      await this.bm25Mirror.deleteDocument(workspaceId, documentId).catch(() => undefined);
    }
  }

  async deleteWorkspace(workspaceId: string, config: VectorStoreConfig): Promise<void> {
    const { apiKey, host } = await this.resolveIndex(config);
    const namespace = this.namespaceFor(workspaceId, config);
    await fetch(`https://${host}/vectors/delete`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Api-Key': apiKey },
      body: JSON.stringify({ namespace, deleteAll: true }),
    });
    if (this.bm25Mirror) {
      await this.bm25Mirror.deleteWorkspace(workspaceId).catch(() => undefined);
    }
  }

  async getStats(workspaceId: string, config: VectorStoreConfig): Promise<VectorStoreStats> {
    const { apiKey, host } = await this.resolveIndex(config);
    const namespace = this.namespaceFor(workspaceId, config);
    const res = await fetch(`https://${host}/describe_index_stats`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Api-Key': apiKey },
      body: JSON.stringify({}),
    });
    if (!res.ok) {
      return { provider: this.id, totalVectors: 0, details: 'Unable to fetch Pinecone stats' };
    }
    const data = (await res.json()) as PineconeStatsResponse;
    return {
      provider: this.id,
      totalVectors: data.namespaces?.[namespace]?.vectorCount ?? 0,
      dimensions: data.dimension,
      details: `Pinecone namespace "${namespace}"`,
    };
  }
}
