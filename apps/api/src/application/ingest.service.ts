import crypto from 'node:crypto';
import type { DocumentRecord, RuntimePipelineConfig } from '@nexus-rag/shared';
import type { CachePort } from '../domain/ports/cache.port.js';
import type { MetadataStorePort } from '../domain/ports/metadata-store.port.js';
import type { StoredChunk } from '../domain/ports/vector-store.port.js';
import { ChunkerRegistry } from '../infrastructure/chunkers/chunker-registry.js';
import { EmbeddingProviderRegistry } from '../infrastructure/embeddings/embedding-registry.js';
import { ParserRegistry } from '../infrastructure/parsers/parser-registry.js';
import { VectorStoreRegistry } from '../infrastructure/vectorstores/vector-store-registry.js';
import { embedWithFallback } from './embed-with-fallback.js';
import { sanitizeIngestedText } from './guardrails.js';

export interface IngestInput {
  workspaceId: string;
  filename: string;
  mimeType: string;
  buffer: Buffer;
  config: RuntimePipelineConfig;
}

export interface IngestOutput {
  document: DocumentRecord;
  chunksCreated: number;
  cachedEmbeddings: number;
  durationMs: number;
  embeddingFallbackReason?: string;
}

export class IngestService {
  constructor(
    private readonly parsers: ParserRegistry,
    private readonly chunkers: ChunkerRegistry,
    private readonly embeddings: EmbeddingProviderRegistry,
    private readonly vectorStores: VectorStoreRegistry,
    private readonly metadata: MetadataStorePort,
    private readonly cache: CachePort
  ) {}

  async ingest(input: IngestInput): Promise<IngestOutput> {
    const start = performance.now();
    const workspace = await this.metadata.getWorkspace(input.workspaceId);
    if (!workspace) {
      throw new Error(`Workspace "${input.workspaceId}" does not exist.`);
    }

    const parsed = await this.parsers.parse(input.buffer, input.filename, input.mimeType);
    const sanitizedText = sanitizeIngestedText(parsed.text);
    if (!sanitizedText.trim()) {
      throw new Error(`No extractable text found in "${input.filename}".`);
    }

    const chunker = this.chunkers.get(input.config.chunking.strategy);
    const chunks = chunker.chunk(sanitizedText, input.config.chunking, {
      ...parsed.metadata,
      workspaceId: input.workspaceId,
    });

    if (chunks.length === 0) {
      throw new Error(`Chunker produced 0 chunks for "${input.filename}".`);
    }

    const documentId = crypto.randomUUID();
    const vectors: number[][] = new Array(chunks.length);
    const uncachedIndices: number[] = [];
    const uncachedTexts: string[] = [];
    let cachedEmbeddings = 0;

    // Check embedding cache per chunk content hash to save API quota & time
    for (let i = 0; i < chunks.length; i += 1) {
      const chunkText = chunks[i]!.text;
      const hash = crypto
        .createHash('sha256')
        .update(`${input.config.embedding.provider}:${input.config.embedding.model}:${chunkText}`)
        .digest('hex');
      const cacheKey = `emb:${hash}`;
      const hit = input.config.cache.enabled
        ? await this.cache.get<number[]>(cacheKey)
        : undefined;
      if (hit && hit.length > 0) {
        vectors[i] = hit;
        cachedEmbeddings += 1;
      } else {
        uncachedIndices.push(i);
        uncachedTexts.push(chunkText);
      }
    }

    let dimensions = vectors.find((v) => v && v.length > 0)?.length ?? 0;
    let modelUsed = input.config.embedding.model;
    let providerUsed = input.config.embedding.provider;
    let embeddingFallbackReason: string | undefined;

    if (uncachedTexts.length > 0) {
      const result = await embedWithFallback(this.embeddings, uncachedTexts, input.config.embedding);
      dimensions = result.dimensions;
      modelUsed = result.modelUsed;
      providerUsed = result.providerUsed;
      embeddingFallbackReason = result.fallbackReason;
      for (let j = 0; j < uncachedIndices.length; j += 1) {
        const targetIdx = uncachedIndices[j]!;
        const vec = result.vectors[j] ?? [];
        vectors[targetIdx] = vec;
        if (input.config.cache.enabled && vec.length > 0) {
          const hash = crypto
            .createHash('sha256')
            .update(
              `${providerUsed}:${modelUsed}:${chunks[targetIdx]!.text}`
            )
            .digest('hex');
          await this.cache.set(`emb:${hash}`, vec, input.config.cache.ttlSeconds);
        }
      }
    }

    const storedChunks: StoredChunk[] = chunks.map((c, idx) => ({
      id: `${documentId}:${c.index}`,
      workspaceId: input.workspaceId,
      documentId,
      filename: input.filename,
      chunkIndex: c.index,
      text: c.text,
      embedding: vectors[idx] ?? [],
      embeddingModel: modelUsed,
      embeddingDimensions: dimensions,
      metadata: c.metadata,
    }));

    const store = this.vectorStores.get(input.config.vectorStore.provider);
    await store.upsert(storedChunks, input.config.vectorStore);

    const record: DocumentRecord = {
      id: documentId,
      workspaceId: input.workspaceId,
      filename: input.filename,
      mimeType: input.mimeType,
      byteSize: input.buffer.byteLength,
      chunkCount: storedChunks.length,
      embeddingProvider: providerUsed,
      embeddingModel: modelUsed,
      embeddingDimensions: dimensions,
      vectorStore: input.config.vectorStore.provider,
      createdAt: new Date().toISOString(),
    };
    await this.metadata.saveDocument(record);

    // Invalidate cached query responses for this workspace when new knowledge arrives
    await this.cache.deleteByPrefix(`query:${input.workspaceId}:`);

    return {
      document: record,
      chunksCreated: storedChunks.length,
      cachedEmbeddings,
      durationMs: Math.round(performance.now() - start),
      ...(embeddingFallbackReason ? { embeddingFallbackReason } : {}),
    };
  }
}
