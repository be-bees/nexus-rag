import { executeHybridSearch } from '../../application/retrieval-helper.js';
import type { CachePort } from '../../domain/ports/cache.port.js';
import type { MetadataStorePort } from '../../domain/ports/metadata-store.port.js';
import type {
  AgentToolPort,
  ToolExecutionContext,
  ToolExecutionResult,
} from '../../domain/ports/tool.port.js';
import { EmbeddingProviderRegistry } from '../embeddings/embedding-registry.js';
import { LocalHybridVectorStore } from '../vectorstores/local-hybrid-store.js';
import { VectorStoreRegistry } from '../vectorstores/vector-store-registry.js';

export function createBuiltInWorkspaceTools(deps: {
  metadata: MetadataStorePort;
  embeddings: EmbeddingProviderRegistry;
  vectorStores: VectorStoreRegistry;
  cache: CachePort;
}): AgentToolPort[] {
  const listDocsTool: AgentToolPort = {
    spec: {
      name: 'list_workspace_documents',
      description:
        'List all documents indexed in the current workspace with filenames, chunk counts, vector store, and dimensions.',
      inputSchema: {
        type: 'object',
        properties: {
          filenameFilter: {
            type: 'string',
            description: 'Optional case-insensitive substring to filter filenames.',
          },
        },
        required: [],
      },
    },
    async execute(args, ctx): Promise<ToolExecutionResult> {
      const docs = await deps.metadata.listDocuments(ctx.workspaceId);
      const filter =
        typeof args.filenameFilter === 'string' ? args.filenameFilter.trim().toLowerCase() : '';
      const filtered = filter
        ? docs.filter((d) => d.filename.toLowerCase().includes(filter))
        : docs;
      if (filtered.length === 0) {
        return { outputText: 'Workspace has 0 indexed documents matching the filter.' };
      }
      const lines = filtered.map(
        (d) =>
          `- ${d.filename} (${d.chunkCount} chunks, store=${d.vectorStore}, dims=${d.embeddingDimensions}, created=${d.createdAt})`
      );
      return {
        outputText: `Documents in workspace "${ctx.workspaceId}" (${filtered.length}):\n${lines.join('\n')}`,
        metadata: { count: filtered.length },
      };
    },
  };

  const searchTool: AgentToolPort = {
    spec: {
      name: 'search_knowledge_base',
      description:
        'Search the workspace documents using Hybrid BM25 + Vector similarity retrieval. Call this to gather grounded [S#] evidence before answering.',
      inputSchema: {
        type: 'object',
        properties: {
          query: {
            type: 'string',
            description: 'Focused search query keywords or semantic question.',
          },
          filename: {
            type: 'string',
            description: 'Optional filename substring filter (e.g. "resume" or "transcript").',
          },
          topK: {
            type: 'number',
            description: 'Optional number of chunks to return (1-12).',
          },
        },
        required: ['query'],
      },
    },
    async execute(args, ctx): Promise<ToolExecutionResult> {
      const query = typeof args.query === 'string' ? args.query.trim() : '';
      if (!query) {
        return { outputText: 'Error: "query" argument is required.' };
      }
      const filename = typeof args.filename === 'string' ? args.filename : undefined;
      const topK =
        typeof args.topK === 'number' && args.topK >= 1 && args.topK <= 12
          ? Math.floor(args.topK)
          : ctx.config.retrieval.topK;

      const res = await executeHybridSearch({
        workspaceId: ctx.workspaceId,
        queryText: query,
        topK,
        filenameFilter: filename,
        config: ctx.config,
        embeddings: deps.embeddings,
        vectorStores: deps.vectorStores,
        cache: deps.cache,
      });

      ctx.metrics.embeddingMs += res.embeddingMs;
      ctx.metrics.retrievalMs += res.retrievalMs;

      if (res.hits.length === 0) {
        return { outputText: `No matching chunks found for query "${query}".` };
      }

      // Assign stable [S1]..[Sn] reference indices across multiple tool calls
      const blocks: string[] = [];
      for (const hit of res.hits) {
        const existing = ctx.citedHits.get(hit.chunk.id);
        if (!existing || hit.score > existing.score) {
          ctx.citedHits.set(hit.chunk.id, hit);
        }
        const refIndex = Array.from(ctx.citedHits.keys()).indexOf(hit.chunk.id) + 1;
        blocks.push(
          `[S${refIndex}] File: ${hit.chunk.filename} | Chunk #${hit.chunk.chunkIndex} | Score: ${hit.score}\n${hit.chunk.text}`
        );
      }

      return {
        outputText: blocks.join('\n\n---\n\n'),
        metadata: {
          hits: res.hits.length,
          embeddingProviderUsed: res.embeddingProviderUsed,
          embeddingModelUsed: res.embeddingModelUsed,
          fallbackReason: res.fallbackReason,
        },
      };
    },
  };

  const readChunksTool: AgentToolPort = {
    spec: {
      name: 'read_document_chunks',
      description:
        'Read sequential chunks from a specific uploaded document by filename and starting chunkIndex (useful when context spans adjacent chunks).',
      inputSchema: {
        type: 'object',
        properties: {
          filename: {
            type: 'string',
            description: 'Exact or partial filename to read.',
          },
          startIndex: {
            type: 'number',
            description: 'Starting chunkIndex (default 0).',
          },
          limit: {
            type: 'number',
            description: 'Maximum chunks to read (1-6, default 3).',
          },
        },
        required: ['filename'],
      },
    },
    async execute(args, ctx): Promise<ToolExecutionResult> {
      const filename = typeof args.filename === 'string' ? args.filename.trim().toLowerCase() : '';
      if (!filename) return { outputText: 'Error: "filename" argument is required.' };
      const startIndex = typeof args.startIndex === 'number' ? Math.max(0, args.startIndex) : 0;
      const limit =
        typeof args.limit === 'number' && args.limit >= 1 && args.limit <= 6 ? args.limit : 3;

      const localStore = deps.vectorStores.get('local');
      if (!(localStore instanceof LocalHybridVectorStore)) {
        return { outputText: 'Sequential chunk reader is only available with local/mirrored index.' };
      }
      const all = await localStore.getWorkspaceChunks(ctx.workspaceId);
      const matched = all
        .filter((c) => c.filename.toLowerCase().includes(filename) && c.chunkIndex >= startIndex)
        .sort((a, b) => a.chunkIndex - b.chunkIndex)
        .slice(0, limit);

      if (matched.length === 0) {
        return { outputText: `No chunks found for "${filename}" starting at #${startIndex}.` };
      }

      const blocks: string[] = [];
      for (const chunk of matched) {
        if (!ctx.citedHits.has(chunk.id)) {
          ctx.citedHits.set(chunk.id, { chunk, score: 1 });
        }
        const refIndex = Array.from(ctx.citedHits.keys()).indexOf(chunk.id) + 1;
        blocks.push(`[S${refIndex}] File: ${chunk.filename} | Chunk #${chunk.chunkIndex}\n${chunk.text}`);
      }
      return { outputText: blocks.join('\n\n---\n\n') };
    },
  };

  const statsTool: AgentToolPort = {
    spec: {
      name: 'get_workspace_stats',
      description: 'Inspect vector store count, dimensions, and cache hit/miss telemetry.',
      inputSchema: {
        type: 'object',
        properties: {
          includeCache: {
            type: 'boolean',
            description: 'Whether to include cache hit/miss telemetry (default true).',
          },
        },
        required: [],
      },
    },
    async execute(_args, ctx): Promise<ToolExecutionResult> {
      const storeStats = await deps.vectorStores
        .get(ctx.config.vectorStore.provider)
        .getStats(ctx.workspaceId, ctx.config.vectorStore);
      const cacheStats = deps.cache.stats();
      return {
        outputText: JSON.stringify({ vectorStore: storeStats, cache: cacheStats }, null, 2),
      };
    },
  };

  return [listDocsTool, searchTool, readChunksTool, statsTool];
}
