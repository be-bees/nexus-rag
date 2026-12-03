import type { ChunkingConfig } from '@nexus-rag/shared';
import type { ChunkingStrategyPort, TextChunk } from '../../domain/ports/chunker.port.js';
import { RecursiveChunker } from './recursive-chunker.js';

const TURN_PATTERN =
  /^(?:\[\d{1,2}:\d{2}(?::\d{2})?\]|\d{1,2}:\d{2}(?::\d{2})?\s*[-–]?|[A-Z][a-zA-Z0-9 ._-]{1,35}:)/;

/**
 * Groups speaker/timestamp dialogue turns so speaker attribution is never severed mid-sentence.
 */
export class TranscriptTurnChunker implements ChunkingStrategyPort {
  readonly id = 'transcript' as const;
  private readonly fallback = new RecursiveChunker();

  chunk(
    text: string,
    config: ChunkingConfig,
    baseMetadata: Record<string, unknown> = {}
  ): TextChunk[] {
    const normalized = text.trim();
    if (!normalized) return [];

    const lines = normalized.split('\n');
    const turns: string[] = [];
    let currentTurn: string[] = [];

    for (const line of lines) {
      if (TURN_PATTERN.test(line.trim()) && currentTurn.length > 0) {
        turns.push(currentTurn.join('\n').trim());
        currentTurn = [line];
      } else {
        currentTurn.push(line);
      }
    }
    if (currentTurn.length > 0) {
      turns.push(currentTurn.join('\n').trim());
    }

    if (turns.length <= 1) {
      return this.fallback.chunk(normalized, config, { ...baseMetadata, chunkStrategy: this.id });
    }

    const chunks: TextChunk[] = [];
    let group: string[] = [];
    let groupLen = 0;

    for (const turn of turns) {
      if (groupLen + turn.length + 1 > config.chunkSize && group.length > 0) {
        chunks.push({
          index: chunks.length,
          text: group.join('\n'),
          metadata: { ...baseMetadata, chunkStrategy: this.id },
        });
        // Keep last turn as contextual overlap if overlap > 0
        const lastTurn = group[group.length - 1] ?? '';
        group = config.chunkOverlap > 0 && lastTurn.length <= config.chunkOverlap * 2 ? [lastTurn] : [];
        groupLen = group.join('\n').length;
      }

      if (turn.length > config.chunkSize) {
        const sub = this.fallback.chunk(turn, config, baseMetadata);
        for (const s of sub) {
          chunks.push({
            index: chunks.length,
            text: s.text,
            metadata: { ...baseMetadata, chunkStrategy: this.id },
          });
        }
      } else {
        group.push(turn);
        groupLen += turn.length + 1;
      }
    }

    if (group.length > 0) {
      chunks.push({
        index: chunks.length,
        text: group.join('\n'),
        metadata: { ...baseMetadata, chunkStrategy: this.id },
      });
    }

    return chunks;
  }
}
