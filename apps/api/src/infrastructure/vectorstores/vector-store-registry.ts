import type { VectorStoreId } from '@nexus-rag/shared';
import type { VectorStorePort } from '../../domain/ports/vector-store.port.js';
import { LocalHybridVectorStore } from './local-hybrid-store.js';
import { PineconeVectorStore } from './pinecone-store.js';

export class VectorStoreRegistry {
  private readonly stores = new Map<VectorStoreId, VectorStorePort>();

  constructor(dataDir: string) {
    const localStore = new LocalHybridVectorStore(dataDir);
    this.register(localStore);
    this.register(new PineconeVectorStore(localStore));
  }

  register(store: VectorStorePort): void {
    this.stores.set(store.id, store);
  }

  get(id: VectorStoreId): VectorStorePort {
    const store = this.stores.get(id);
    if (!store) {
      throw new Error(`Unsupported vector store "${id}"`);
    }
    return store;
  }
}
