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

const PINECONE_API_VERSION = '2026-07';

interface PineconeSchemaField {
  dense_vector?: { dimension?: number; metric?: string };
  sparse_vector?: Record<string, unknown>;
  full_text_search?: boolean | Record<string, unknown>;
  embed?: Record<string, unknown>;
  type?: string;
}

interface PineconeIndexDescribeResponse {
  name?: string;
  host?: string;
  dimension?: number;
  metric?: string;
  schema?: {
    fields?: Record<string, PineconeSchemaField>;
  };
}

interface PineconeIndexListResponse {
  indexes?: PineconeIndexDescribeResponse[];
}

export interface PineconeSchemaInfo {
  denseVectorField?: string;
  denseDimension?: number;
  embedTextField?: string;
  fullTextField?: string;
}

export interface PineconeIndexSummary {
  name: string;
  host: string;
  dimension?: number;
  metric?: string;
  hasSchema?: boolean;
  schemaInfo?: PineconeSchemaInfo;
}

function extractSchemaInfo(
  fields?: Record<string, PineconeSchemaField>,
  fallbackDim?: number
): PineconeSchemaInfo | undefined {
  if (!fields || Object.keys(fields).length === 0) return undefined;
  let denseVectorField: string | undefined;
  let denseDimension: number | undefined = fallbackDim;
  let embedTextField: string | undefined;
  let fullTextField: string | undefined;

  for (const [name, spec] of Object.entries(fields)) {
    if (!spec || typeof spec !== 'object') continue;
    if (spec.dense_vector) {
      denseVectorField = name;
      if (typeof spec.dense_vector.dimension === 'number') {
        denseDimension = spec.dense_vector.dimension;
      }
    }
    if (spec.embed) {
      embedTextField = name;
    }
    if (spec.full_text_search) {
      fullTextField = name;
    }
  }

  return { denseVectorField, denseDimension, embedTextField, fullTextField };
}

export async function listPineconeIndexes(apiKey: string): Promise<PineconeIndexSummary[]> {
  const key = apiKey.trim();
  if (!key) return [];
  const res = await fetch('https://api.pinecone.io/indexes', {
    headers: {
      'Api-Key': key,
      'X-Pinecone-Api-Version': PINECONE_API_VERSION,
    },
    signal: AbortSignal.timeout(6000),
  });
  if (!res.ok) {
    const body = await res.text();
    throw new Error(`Pinecone list indexes error (${res.status}): ${body.slice(0, 300)}`);
  }
  const data = (await res.json()) as PineconeIndexListResponse;
  return (data.indexes ?? [])
    .filter(
      (i): i is Required<Pick<PineconeIndexDescribeResponse, 'name' | 'host'>> &
        PineconeIndexDescribeResponse => Boolean(i.name && i.host)
    )
    .map((i) => {
      const schemaInfo = extractSchemaInfo(i.schema?.fields, i.dimension);
      return {
        name: i.name,
        host: i.host,
        dimension: schemaInfo?.denseDimension ?? i.dimension,
        metric: i.metric,
        hasSchema: Boolean(i.schema),
        schemaInfo,
      };
    });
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
    throw new Error(
      `Failed to create Pinecone index "${name}" (${res.status}): ${body.slice(0, 350)}`
    );
  }
  const data = (await res.json()) as PineconeIndexDescribeResponse;
  return {
    name: data.name ?? name.trim(),
    host: data.host ?? '',
    dimension: data.dimension ?? dimension,
    metric: data.metric ?? 'cosine',
    hasSchema: false,
  };
}

interface PineconeQueryMatch {
  id?: string;
  _id?: string;
  score?: number;
  _score?: number;
  metadata?: Record<string, unknown>;
  fields?: Record<string, unknown>;
  document?: Record<string, unknown>;
  [key: string]: unknown;
}

interface PineconeQueryResponse {
  matches?: PineconeQueryMatch[];
}

interface PineconeStatsResponse {
  dimension?: number;
  totalVectorCount?: number;
  namespaces?: Record<string, { vectorCount?: number }>;
}

interface ResolvedPineconeIndex {
  apiKey: string;
  host: string;
  dimension?: number;
  schemaInfo?: PineconeSchemaInfo;
}

/**
 * Pinecone Serverless REST adapter implementing VectorStorePort.
 * Supports BOTH:
 * - Standard Vector Indexes (`/vectors/upsert`, `/query`)
 * - Pinecone 2026-07 Document-Schema Indexes (`/namespaces/{ns}/documents/upsert`, `/documents/search`)
 * Plus pre-flight dimension checks and local BM25 mirror hybrid RRF fusion.
 */
export class PineconeVectorStore implements VectorStorePort {
  readonly id = 'pinecone' as const;
  private readonly hostCache = new Map<string, Omit<ResolvedPineconeIndex, 'apiKey'>>();

  constructor(private readonly bm25Mirror?: LocalHybridVectorStore) {}

  private async describeByName(
    apiKey: string,
    indexName: string
  ): Promise<Omit<ResolvedPineconeIndex, 'apiKey'>> {
    const res = await fetch(`https://api.pinecone.io/indexes/${encodeURIComponent(indexName)}`, {
      headers: {
        'Api-Key': apiKey,
        'X-Pinecone-Api-Version': PINECONE_API_VERSION,
      },
    });
    if (!res.ok) {
      const body = await res.text();
      if (res.status === 404) {
        const available = await listPineconeIndexes(apiKey).catch(() => []);
        const hint =
          available.length > 0
            ? `Available indexes on your key: ${available.map((i) => `${i.name} (${i.dimension ?? '?'}d)`).join(', ')}.`
            : 'No indexes exist yet on your Pinecone key — click "Fetch Indexes" or "Create 768d Index" in the Engine drawer.';
        throw new Error(`Pinecone index "${indexName}" not found (404). ${hint}`);
      }
      throw new Error(
        `Failed to resolve Pinecone index "${indexName}" (${res.status}): ${body.slice(0, 300)}`
      );
    }

    const data = (await res.json()) as PineconeIndexDescribeResponse;
    if (!data.host) {
      throw new Error(`Pinecone index "${indexName}" did not return a host endpoint.`);
    }
    const schemaInfo = extractSchemaInfo(data.schema?.fields, data.dimension);
    return {
      host: data.host,
      dimension: schemaInfo?.denseDimension ?? data.dimension,
      schemaInfo,
    };
  }

  private async resolveIndex(config: VectorStoreConfig): Promise<ResolvedPineconeIndex> {
    const apiKey = config.pineconeApiKey?.trim();
    if (!apiKey) {
      throw new Error(
        'Missing Pinecone API key. Add PINECONE_API_KEY in .env or enter it in the Engine Config drawer.'
      );
    }

    const indexName = config.pineconeIndexName?.trim();
    const explicitHost = config.pineconeHost
      ?.trim()
      .replace(/^https?:\/\//, '')
      .replace(/\/+$/, '');

    const cacheKey = `${apiKey.slice(-6)}:${indexName || explicitHost}`;
    const cached = this.hostCache.get(cacheKey);
    if (cached) {
      return { apiKey, ...cached };
    }

    if (indexName) {
      const resolved = await this.describeByName(apiKey, indexName);
      this.hostCache.set(cacheKey, resolved);
      return { apiKey, ...resolved };
    }

    if (explicitHost) {
      // Match host against listPineconeIndexes to detect 2026-07 document schemas accurately
      const all = await listPineconeIndexes(apiKey).catch(() => []);
      const matched = all.find((i) => i.host === explicitHost);
      const resolved: Omit<ResolvedPineconeIndex, 'apiKey'> = {
        host: explicitHost,
        dimension: matched?.dimension,
        schemaInfo: matched?.schemaInfo,
      };
      this.hostCache.set(cacheKey, resolved);
      return { apiKey, ...resolved };
    }

    throw new Error('Provide either a Pinecone Index Name or Pinecone Host URL.');
  }

  private namespaceFor(workspaceId: string, config: VectorStoreConfig): string {
    return config.namespace?.trim() || workspaceId;
  }

  private async upsertDocumentsApi(
    chunks: StoredChunk[],
    resolved: ResolvedPineconeIndex,
    namespace: string
  ): Promise<void> {
    const schema = resolved.schemaInfo ?? { fullTextField: 'text', embedTextField: 'chunk_text' };
    if (
      schema.denseVectorField &&
      !schema.embedTextField &&
      resolved.dimension !== undefined &&
      resolved.dimension !== chunks[0]!.embeddingDimensions
    ) {
      throw new Error(
        `Embedding dimension mismatch: Pinecone index expects ${resolved.dimension} dims, active embedder produced ${chunks[0]!.embeddingDimensions}. Sync Dims or click "Create 768d Index".`
      );
    }

    const batchSize = 50;
    for (let i = 0; i < chunks.length; i += batchSize) {
      const batch = chunks.slice(i, i + batchSize);
      const documents = batch.map((c) => {
        const doc: Record<string, unknown> = {
          _id: c.id,
          workspaceId: c.workspaceId,
          documentId: c.documentId,
          filename: c.filename,
          chunkIndex: c.chunkIndex,
          text: c.text.slice(0, 35000),
          embeddingModel: c.embeddingModel,
          embeddingDimensions: c.embeddingDimensions,
        };
        if (schema.denseVectorField) {
          doc[schema.denseVectorField] = c.embedding;
        }
        if (schema.embedTextField) {
          doc[schema.embedTextField] = c.text.slice(0, 35000);
        }
        if (schema.fullTextField && schema.fullTextField !== 'text') {
          doc[schema.fullTextField] = c.text.slice(0, 35000);
        }
        return doc;
      });

      const res = await fetch(
        `https://${resolved.host}/namespaces/${encodeURIComponent(namespace)}/documents/upsert`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'Api-Key': resolved.apiKey,
            'X-Pinecone-Api-Version': PINECONE_API_VERSION,
          },
          body: JSON.stringify({ documents }),
        }
      );

      if (!res.ok) {
        const body = await res.text();
        throw new Error(`Pinecone documents upsert error (${res.status}): ${body.slice(0, 400)}`);
      }
    }
  }

  async upsert(chunks: StoredChunk[], config: VectorStoreConfig): Promise<void> {
    if (chunks.length === 0) return;
    const resolved = await this.resolveIndex(config);
    const namespace = this.namespaceFor(chunks[0]!.workspaceId, config);

    if (resolved.schemaInfo) {
      await this.upsertDocumentsApi(chunks, resolved, namespace);
    } else {
      const chunkDim = chunks[0]!.embeddingDimensions;
      if (resolved.dimension !== undefined && resolved.dimension !== chunkDim) {
        throw new Error(
          `Embedding dimension mismatch: Pinecone index expects ${resolved.dimension} dimensions, but active embedding model produced ${chunkDim}. Switch embedding model/dimensions or click "Create 768d Index".`
        );
      }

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

        const res = await fetch(`https://${resolved.host}/vectors/upsert`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'Api-Key': resolved.apiKey,
          },
          body: JSON.stringify({ vectors, namespace }),
        });

        if (!res.ok) {
          const body = await res.text();
          if (body.includes('document schema')) {
            // Index was accessed by host without cached schema; fetch schema & retry via Documents API
            const indexName = config.pineconeIndexName?.trim();
            if (indexName) {
              const refreshed = await this.describeByName(resolved.apiKey, indexName);
              const updated: ResolvedPineconeIndex = { apiKey: resolved.apiKey, ...refreshed };
              this.hostCache.set(`${resolved.apiKey.slice(-6)}:${indexName}`, refreshed);
              await this.upsertDocumentsApi(chunks, updated, namespace);
              break;
            }
          }
          throw new Error(`Pinecone upsert error (${res.status}): ${body.slice(0, 400)}`);
        }
      }
    }

    if (this.bm25Mirror) {
      await this.bm25Mirror.upsert(chunks).catch(() => undefined);
    }
  }

  private extractMatchRecord(match: PineconeQueryMatch): Record<string, unknown> {
    return {
      ...match,
      ...(match.fields && typeof match.fields === 'object' ? match.fields : {}),
      ...(match.document && typeof match.document === 'object' ? match.document : {}),
      ...(match.metadata && typeof match.metadata === 'object' ? match.metadata : {}),
    };
  }

  private async searchDocumentsApi(
    query: VectorSearchQuery,
    resolved: ResolvedPineconeIndex,
    namespace: string
  ): Promise<PineconeQueryMatch[]> {
    const schema = resolved.schemaInfo ?? {};
    const scoreBy: Array<Record<string, unknown>> = [];

    if (
      schema.denseVectorField &&
      query.queryVector?.length &&
      (resolved.dimension === undefined || query.queryVector.length === resolved.dimension)
    ) {
      scoreBy.push({
        type: 'dense_vector',
        fields: [schema.denseVectorField],
        values: query.queryVector,
      });
    } else if (schema.embedTextField) {
      scoreBy.push({
        type: 'embed',
        fields: [schema.embedTextField],
        query: query.queryText,
      });
    } else if (schema.denseVectorField && query.queryVector?.length) {
      scoreBy.push({
        type: 'dense_vector',
        fields: [schema.denseVectorField],
        values: query.queryVector,
      });
    } else if (schema.fullTextField) {
      scoreBy.push({
        type: 'text',
        fields: [schema.fullTextField],
        query: query.queryText,
      });
    } else {
      throw new Error(
        `Pinecone document-schema index has no searchable embed, dense_vector, or full_text_search field.`
      );
    }

    const storedFields = Array.from(
      new Set(
        [
          'text',
          schema.embedTextField,
          schema.fullTextField,
          'filename',
          'chunkIndex',
          'documentId',
          'workspaceId',
          'embeddingModel',
          'embeddingDimensions',
        ].filter((f): f is string => Boolean(f))
      )
    );

    const postSearch = (includeFields?: string[]) =>
      fetch(
        `https://${resolved.host}/namespaces/${encodeURIComponent(namespace)}/documents/search`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'Api-Key': resolved.apiKey,
            'X-Pinecone-Api-Version': PINECONE_API_VERSION,
          },
          body: JSON.stringify({
            top_k: query.topK * 2,
            score_by: scoreBy,
            ...(includeFields && includeFields.length > 0
              ? { include_fields: includeFields }
              : {}),
          }),
        }
      );

    let res = await postSearch(storedFields);
    // Integrated-embed document schemas configured to omit source text reject requesting the embed field
    if (res.status === 400) {
      const safeMetaFields = storedFields.filter(
        (f) => f !== schema.embedTextField && f !== 'text'
      );
      const retryRes = await postSearch(
        safeMetaFields.length > 0
          ? safeMetaFields
          : ['filename', 'chunkIndex', 'documentId', 'workspaceId']
      );
      if (retryRes.ok) {
        res = retryRes;
      }
    }

    if (!res.ok) {
      const body = await res.text();
      throw new Error(`Pinecone documents search error (${res.status}): ${body.slice(0, 400)}`);
    }

    const data = (await res.json()) as PineconeQueryResponse;
    return data.matches ?? [];
  }

  async search(query: VectorSearchQuery, config: VectorStoreConfig): Promise<VectorSearchHit[]> {
    if (query.mode === 'bm25' && this.bm25Mirror) {
      return this.bm25Mirror.search(query);
    }

    const resolved = await this.resolveIndex(config);
    const namespace = this.namespaceFor(query.workspaceId, config);
    const qVec = query.queryVector;

    let rawMatches: PineconeQueryMatch[] = [];

    if (resolved.schemaInfo) {
      rawMatches = await this.searchDocumentsApi(query, resolved, namespace);
    } else {
      if (!qVec || qVec.length === 0) {
        throw new Error('Pinecone vector search requires a non-empty query embedding.');
      }
      if (resolved.dimension !== undefined && resolved.dimension !== qVec.length) {
        throw new Error(
          `Query dimension mismatch: Pinecone index expects ${resolved.dimension} dims, active embedding model produced ${qVec.length}.`
        );
      }

      const res = await fetch(`https://${resolved.host}/query`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Api-Key': resolved.apiKey,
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
        if (body.includes('document schema')) {
          const indexName = config.pineconeIndexName?.trim();
          if (indexName) {
            const refreshed = await this.describeByName(resolved.apiKey, indexName);
            const updated: ResolvedPineconeIndex = { apiKey: resolved.apiKey, ...refreshed };
            this.hostCache.set(`${resolved.apiKey.slice(-6)}:${indexName}`, refreshed);
            rawMatches = await this.searchDocumentsApi(query, updated, namespace);
          } else {
            throw new Error(`Pinecone query error (${res.status}): ${body.slice(0, 400)}`);
          }
        } else {
          throw new Error(`Pinecone query error (${res.status}): ${body.slice(0, 400)}`);
        }
      } else {
        const data = (await res.json()) as PineconeQueryResponse;
        rawMatches = data.matches ?? [];
      }
    }

    const mirrorChunks = this.bm25Mirror
      ? await this.bm25Mirror.getWorkspaceChunks(query.workspaceId)
      : [];
    const mirrorById = new Map<string, StoredChunk>(mirrorChunks.map((c) => [c.id, c]));

    const pineconeChunks: StoredChunk[] = [];
    const vectorScores = new Map<string, number>();

    for (const match of rawMatches) {
      const rec = this.extractMatchRecord(match);
      const chunkId = String(match.id ?? match._id ?? rec.id ?? rec._id ?? '');
      if (!chunkId) continue;

      const mirrored = mirrorById.get(chunkId);
      const embedField = resolved.schemaInfo?.embedTextField;
      const fullTextField = resolved.schemaInfo?.fullTextField;
      const text =
        (typeof rec.text === 'string' && rec.text) ||
        (embedField && typeof rec[embedField] === 'string' && String(rec[embedField])) ||
        (fullTextField && typeof rec[fullTextField] === 'string' && String(rec[fullTextField])) ||
        mirrored?.text ||
        '';
      if (!text) continue;

      const chunk: StoredChunk = {
        id: chunkId,
        workspaceId: String(rec.workspaceId ?? mirrored?.workspaceId ?? query.workspaceId),
        documentId: String(rec.documentId ?? mirrored?.documentId ?? 'unknown'),
        filename: String(rec.filename ?? mirrored?.filename ?? 'unknown'),
        chunkIndex:
          typeof rec.chunkIndex === 'number'
            ? rec.chunkIndex
            : (mirrored?.chunkIndex ?? 0),
        text,
        embedding: [],
        embeddingModel: String(
          rec.embeddingModel ?? mirrored?.embeddingModel ?? query.embeddingModel ?? 'pinecone'
        ),
        embeddingDimensions:
          typeof rec.embeddingDimensions === 'number'
            ? rec.embeddingDimensions
            : (mirrored?.embeddingDimensions ?? qVec?.length ?? resolved.dimension ?? 0),
      };
      pineconeChunks.push(chunk);
      vectorScores.set(chunk.id, Math.max(0, Number(match.score ?? match._score ?? 0)));
    }

    if (query.mode === 'vector') {
      return pineconeChunks
        .map((chunk) => {
          const score = Number((vectorScores.get(chunk.id) ?? 0).toFixed(4));
          return { chunk, score, vectorScore: score };
        })
        .filter((h) => h.score >= (query.minScore ?? 0))
        .slice(0, query.topK);
    }

    const mergedMap = new Map<string, StoredChunk>();
    for (const c of mirrorChunks) mergedMap.set(c.id, c);
    for (const c of pineconeChunks) mergedMap.set(c.id, c);

    const combinedChunks = Array.from(mergedMap.values());
    if (combinedChunks.length === 0) return [];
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
    const resolved = await this.resolveIndex(config);
    const namespace = this.namespaceFor(workspaceId, config);
    const url = resolved.schemaInfo
      ? `https://${resolved.host}/namespaces/${encodeURIComponent(namespace)}/documents/delete`
      : `https://${resolved.host}/vectors/delete`;

    await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Api-Key': resolved.apiKey,
        ...(resolved.schemaInfo ? { 'X-Pinecone-Api-Version': PINECONE_API_VERSION } : {}),
      },
      body: JSON.stringify({
        ...(resolved.schemaInfo ? {} : { namespace }),
        filter: { documentId: { $eq: documentId } },
      }),
    });
    if (this.bm25Mirror) {
      await this.bm25Mirror.deleteDocument(workspaceId, documentId).catch(() => undefined);
    }
  }

  async deleteWorkspace(workspaceId: string, config: VectorStoreConfig): Promise<void> {
    const resolved = await this.resolveIndex(config);
    const namespace = this.namespaceFor(workspaceId, config);
    const url = resolved.schemaInfo
      ? `https://${resolved.host}/namespaces/${encodeURIComponent(namespace)}/documents/delete`
      : `https://${resolved.host}/vectors/delete`;

    await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Api-Key': resolved.apiKey,
        ...(resolved.schemaInfo ? { 'X-Pinecone-Api-Version': PINECONE_API_VERSION } : {}),
      },
      body: JSON.stringify({
        ...(resolved.schemaInfo ? {} : { namespace }),
        deleteAll: true,
      }),
    });
    if (this.bm25Mirror) {
      await this.bm25Mirror.deleteWorkspace(workspaceId).catch(() => undefined);
    }
  }

  async getStats(workspaceId: string, config: VectorStoreConfig): Promise<VectorStoreStats> {
    const resolved = await this.resolveIndex(config);
    const namespace = this.namespaceFor(workspaceId, config);
    const res = await fetch(`https://${resolved.host}/describe_index_stats`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Api-Key': resolved.apiKey,
      },
      body: JSON.stringify({}),
    });
    if (!res.ok) {
      return {
        provider: this.id,
        totalVectors: 0,
        dimensions: resolved.dimension,
        details: 'Unable to fetch Pinecone stats',
      };
    }
    const data = (await res.json()) as PineconeStatsResponse;
    return {
      provider: this.id,
      totalVectors: data.namespaces?.[namespace]?.vectorCount ?? 0,
      dimensions: data.dimension ?? resolved.dimension,
      details: `Pinecone namespace "${namespace}"${resolved.schemaInfo ? ' (2026-07 schema)' : ''}`,
    };
  }

  async listNamespaces(config: VectorStoreConfig): Promise<string[]> {
    const resolved = await this.resolveIndex(config);
    const names = new Set<string>();

    // 1. /describe_index_stats works across both standard vector & document-schema indexes
    const statsRes = await fetch(`https://${resolved.host}/describe_index_stats`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Api-Key': resolved.apiKey,
      },
      body: JSON.stringify({}),
    }).catch(() => undefined);
    if (statsRes?.ok) {
      const data = (await statsRes.json()) as PineconeStatsResponse;
      for (const ns of Object.keys(data.namespaces ?? {})) {
        if (ns.trim()) names.add(ns);
      }
    }

    // 2. Also query 2026-07 /namespaces when empty or using a document schema
    if (resolved.schemaInfo || names.size === 0) {
      const nsRes = await fetch(`https://${resolved.host}/namespaces?limit=100`, {
        headers: {
          'Api-Key': resolved.apiKey,
          'X-Pinecone-Api-Version': PINECONE_API_VERSION,
        },
      }).catch(() => undefined);
      if (nsRes?.ok) {
        const data = (await nsRes.json()) as {
          namespaces?: Array<{ name?: string } | string>;
        };
        for (const item of data.namespaces ?? []) {
          const nsName = typeof item === 'string' ? item : item?.name;
          if (nsName?.trim()) names.add(nsName);
        }
      }
    }

    return Array.from(names);
  }

  /**
   * Lists and fetches stored chunk records from a Pinecone namespace so document
   * metadata and local BM25 mirrors can be reconstructed after container restarts.
   */
  async exportNamespaceChunks(
    workspaceId: string,
    config: VectorStoreConfig,
    maxChunks = 5000
  ): Promise<StoredChunk[]> {
    const resolved = await this.resolveIndex(config);
    const namespace = this.namespaceFor(workspaceId, config);
    const chunks: StoredChunk[] = [];

    if (resolved.schemaInfo) {
      const schema = resolved.schemaInfo;
      const ids: string[] = [];
      let paginationToken: string | undefined;

      do {
        const res = await fetch(
          `https://${resolved.host}/namespaces/${encodeURIComponent(namespace)}/documents/list`,
          {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              'Api-Key': resolved.apiKey,
              'X-Pinecone-Api-Version': PINECONE_API_VERSION,
            },
            body: JSON.stringify({
              limit: 100,
              ...(paginationToken ? { pagination_token: paginationToken } : {}),
            }),
          }
        );
        if (!res.ok) break;
        const data = (await res.json()) as {
          documents?: Array<{ _id?: string; id?: string }>;
          matches?: Array<{ _id?: string; id?: string }>;
          vectors?: Array<{ id?: string; _id?: string }>;
          ids?: string[];
          pagination?: { next?: string };
        };
        const items = data.documents ?? data.matches ?? data.vectors ?? [];
        for (const item of items) {
          const id = item?._id ?? item?.id;
          if (id) ids.push(id);
        }
        for (const id of data.ids ?? []) {
          if (id) ids.push(id);
        }
        paginationToken = data.pagination?.next;
      } while (paginationToken && ids.length < maxChunks);

      const storedFields = Array.from(
        new Set(
          [
            'text',
            schema.embedTextField,
            schema.fullTextField,
            'filename',
            'chunkIndex',
            'documentId',
            'workspaceId',
            'embeddingModel',
            'embeddingDimensions',
          ].filter((f): f is string => Boolean(f))
        )
      );

      for (let i = 0; i < ids.length; i += 100) {
        const batchIds = ids.slice(i, i + 100);
        const fetchDocs = (includeFields: string[]) =>
          fetch(
            `https://${resolved.host}/namespaces/${encodeURIComponent(namespace)}/documents/fetch`,
            {
              method: 'POST',
              headers: {
                'Content-Type': 'application/json',
                'Api-Key': resolved.apiKey,
                'X-Pinecone-Api-Version': PINECONE_API_VERSION,
              },
              body: JSON.stringify({
                ids: batchIds,
                include_fields: includeFields,
              }),
            }
          );

        let fetchRes = await fetchDocs(storedFields);
        if (fetchRes.status === 400) {
          const safeMetaFields = storedFields.filter(
            (f) => f !== schema.embedTextField && f !== 'text'
          );
          const retry = await fetchDocs(
            safeMetaFields.length > 0
              ? safeMetaFields
              : ['filename', 'chunkIndex', 'documentId', 'workspaceId']
          );
          if (retry.ok) fetchRes = retry;
        }
        if (!fetchRes.ok) continue;

        const data = (await fetchRes.json()) as {
          documents?: Record<string, PineconeQueryMatch> | PineconeQueryMatch[];
          records?: Record<string, PineconeQueryMatch>;
          vectors?: Record<string, PineconeQueryMatch>;
        };
        const entries: Array<[string, PineconeQueryMatch]> = Array.isArray(data.documents)
          ? data.documents.map((d) => [String(d._id ?? d.id ?? ''), d])
          : Object.entries(data.documents ?? data.records ?? data.vectors ?? {});

        for (const [keyId, raw] of entries) {
          const rec = this.extractMatchRecord(raw);
          const id = String(raw._id ?? raw.id ?? keyId ?? '');
          if (!id) continue;
          const text =
            (typeof rec.text === 'string' && rec.text) ||
            (schema.embedTextField &&
              typeof rec[schema.embedTextField] === 'string' &&
              String(rec[schema.embedTextField])) ||
            (schema.fullTextField &&
              typeof rec[schema.fullTextField] === 'string' &&
              String(rec[schema.fullTextField])) ||
            '';
          chunks.push({
            id,
            workspaceId: String(rec.workspaceId ?? workspaceId),
            documentId: String(rec.documentId ?? `${namespace}-${rec.filename ?? 'recovered'}`),
            filename: String(rec.filename ?? 'recovered-document'),
            chunkIndex: typeof rec.chunkIndex === 'number' ? rec.chunkIndex : chunks.length,
            text,
            embedding: [],
            embeddingModel: String(rec.embeddingModel ?? 'pinecone'),
            embeddingDimensions:
              typeof rec.embeddingDimensions === 'number'
                ? rec.embeddingDimensions
                : (resolved.dimension ?? 0),
          });
        }
      }
    } else {
      const ids: string[] = [];
      let paginationToken: string | undefined;

      do {
        const params = new URLSearchParams({ namespace, limit: '100' });
        if (paginationToken) params.set('pagination_token', paginationToken);
        const res = await fetch(`https://${resolved.host}/vectors/list?${params.toString()}`, {
          headers: { 'Api-Key': resolved.apiKey },
        });
        if (!res.ok) break;
        const data = (await res.json()) as {
          vectors?: Array<{ id?: string }>;
          pagination?: { next?: string };
        };
        for (const v of data.vectors ?? []) {
          if (v?.id) ids.push(v.id);
        }
        paginationToken = data.pagination?.next;
      } while (paginationToken && ids.length < maxChunks);

      for (let i = 0; i < ids.length; i += 50) {
        const batchIds = ids.slice(i, i + 50);
        const params = new URLSearchParams({ namespace });
        for (const id of batchIds) params.append('ids', id);
        const fetchRes = await fetch(`https://${resolved.host}/vectors/fetch?${params.toString()}`, {
          headers: { 'Api-Key': resolved.apiKey },
        });
        if (!fetchRes.ok) continue;

        const data = (await fetchRes.json()) as {
          vectors?: Record<string, PineconeQueryMatch>;
        };
        for (const [keyId, raw] of Object.entries(data.vectors ?? {})) {
          const rec = this.extractMatchRecord(raw);
          const text = typeof rec.text === 'string' ? rec.text : '';
          if (!text) continue;
          chunks.push({
            id: String(raw.id ?? keyId),
            workspaceId: String(rec.workspaceId ?? workspaceId),
            documentId: String(rec.documentId ?? `${namespace}-${rec.filename ?? 'recovered'}`),
            filename: String(rec.filename ?? 'recovered-document'),
            chunkIndex: typeof rec.chunkIndex === 'number' ? rec.chunkIndex : chunks.length,
            text,
            embedding: Array.isArray(raw.values) ? raw.values : [],
            embeddingModel: String(rec.embeddingModel ?? 'pinecone'),
            embeddingDimensions:
              typeof rec.embeddingDimensions === 'number'
                ? rec.embeddingDimensions
                : (resolved.dimension ?? 0),
          });
        }
      }
    }

    const hydrated = chunks.filter((c) => c.text.length > 0);
    if (this.bm25Mirror && hydrated.length > 0) {
      await this.bm25Mirror.upsert(hydrated).catch(() => undefined);
    }
    return chunks;
  }
}
