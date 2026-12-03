import type { ChunkingStrategyId } from '@nexus-rag/shared';
import type { ChunkingStrategyPort } from '../../domain/ports/chunker.port.js';
import { MarkdownCodeChunker } from './markdown-chunker.js';
import { RecursiveChunker } from './recursive-chunker.js';
import { TranscriptTurnChunker } from './transcript-chunker.js';

export class ChunkerRegistry {
  private readonly strategies = new Map<ChunkingStrategyId, ChunkingStrategyPort>();

  constructor() {
    this.register(new RecursiveChunker());
    this.register(new MarkdownCodeChunker());
    this.register(new TranscriptTurnChunker());
  }

  register(strategy: ChunkingStrategyPort): void {
    this.strategies.set(strategy.id, strategy);
  }

  get(id: ChunkingStrategyId): ChunkingStrategyPort {
    return this.strategies.get(id) ?? this.strategies.get('recursive')!;
  }
}
