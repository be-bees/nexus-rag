import type { DocumentRecord, VectorStoreConfig } from '@nexus-rag/shared';
import type { MetadataStorePort } from '../domain/ports/metadata-store.port.js';
import type { StoredChunk } from '../domain/ports/vector-store.port.js';
import { PineconeVectorStore } from '../infrastructure/vectorstores/pinecone-store.js';
import { VectorStoreRegistry } from '../infrastructure/vectorstores/vector-store-registry.js';

function guessMimeType(filename: string): string {
  const lower = filename.toLowerCase();
  if (lower.endsWith('.pdf')) return 'application/pdf';
  if (lower.endsWith('.md') || lower.endsWith('.markdown')) return 'text/markdown';
  if (lower.endsWith('.json')) return 'application/json';
  if (lower.endsWith('.csv')) return 'text/csv';
  return 'text/plain';
}

function inferEmbeddingProvider(
  model: string | undefined
): DocumentRecord['embeddingProvider'] {
  const m = (model ?? '').toLowerCase();
  if (m.includes('gemini')) return 'gemini';
  if (m.includes('local') || m.includes('tfidf')) return 'local-sparse';
  if (m.includes('nomic') || m.includes('ollama') || m.includes('mxbai')) return 'ollama';
  return 'openai-compat';
}

export interface SyncPineconeResult {
  namespacesChecked: string[];
  recoveredDocuments: number;
}

/**
 * Reconstructs missing workspaces, DocumentRecords, and local BM25 mirror chunks
 * from Pinecone when ephemeral container storage resets.
 */
export async function syncWorkspacesFromPinecone(deps: {
  vectorStores: VectorStoreRegistry;
  metadata: MetadataStorePort;
  vectorStoreConfig: VectorStoreConfig;
  targetWorkspaceId?: string;
}): Promise<SyncPineconeResult> {
  const { vectorStores, metadata, vectorStoreConfig, targetWorkspaceId } = deps;
  if (!vectorStoreConfig.pineconeApiKey?.trim()) {
    return { namespacesChecked: [], recoveredDocuments: 0 };
  }
  if (!vectorStoreConfig.pineconeIndexName?.trim() && !vectorStoreConfig.pineconeHost?.trim()) {
    return { namespacesChecked: [], recoveredDocuments: 0 };
  }

  const store = vectorStores.get('pinecone');
  if (!(store instanceof PineconeVectorStore)) {
    return { namespacesChecked: [], recoveredDocuments: 0 };
  }

  const discoveredNamespaces = await store
    .listNamespaces(vectorStoreConfig)
    .catch(() => [] as string[]);

  const namespaceSet = new Set<string>(discoveredNamespaces);
  if (targetWorkspaceId?.trim()) {
    namespaceSet.add(targetWorkspaceId.trim());
  }

  const namespacesChecked = Array.from(namespaceSet);
  let recoveredDocuments = 0;

  for (const ns of namespacesChecked) {
    // Only auto-create workspaces for namespaces that actually have vectors in Pinecone
    // (or were explicitly requested).
    const existingWs = await metadata.getWorkspace(ns);
    if (!existingWs) {
      await metadata.saveWorkspace({
        id: ns,
        name: ns === 'default' ? 'Default Workspace' : ns,
        profileId: 'general-docs',
        createdAt: new Date().toISOString(),
        documentCount: 0,
        chunkCount: 0,
      });
    }

    const existingDocs = await metadata.listDocuments(ns);
    if (existingDocs.length > 0) {
      continue;
    }

    const perNamespaceConfig: VectorStoreConfig = {
      ...vectorStoreConfig,
      namespace: undefined,
    };
    const chunks = await store.exportNamespaceChunks(ns, perNamespaceConfig).catch(() => []);
    if (chunks.length === 0) continue;

    const byDoc = new Map<string, StoredChunk[]>();
    for (const chunk of chunks) {
      const list = byDoc.get(chunk.documentId) ?? [];
      list.push(chunk);
      byDoc.set(chunk.documentId, list);
    }

    for (const [docId, docChunks] of byDoc.entries()) {
      const first = docChunks[0]!;
      const doc: DocumentRecord = {
        id: docId,
        workspaceId: ns,
        filename: first.filename,
        mimeType: guessMimeType(first.filename),
        byteSize: docChunks.reduce((sum, c) => sum + c.text.length, 0),
        chunkCount: docChunks.length,
        vectorStore: 'pinecone',
        embeddingProvider: inferEmbeddingProvider(first.embeddingModel),
        embeddingModel: first.embeddingModel || 'pinecone',
        embeddingDimensions: first.embeddingDimensions || 0,
        createdAt: new Date().toISOString(),
      };
      await metadata.saveDocument(doc);
      recoveredDocuments += 1;
    }
  }

  return { namespacesChecked, recoveredDocuments };
}
