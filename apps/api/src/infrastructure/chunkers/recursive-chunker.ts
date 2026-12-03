import type { ChunkingConfig } from '@nexus-rag/shared';
import type { ChunkingStrategyPort, TextChunk } from '../../domain/ports/chunker.port.js';

const SEPARATORS = ['\n\n', '\n', '. ', '! ', '? ', ' ', ''];

function splitRecursive(text: string, maxSize: number, sepIndex = 0): string[] {
  if (text.length <= maxSize) return [text];
  if (sepIndex >= SEPARATORS.length - 1) {
    const parts: string[] = [];
    for (let i = 0; i < text.length; i += maxSize) {
      parts.push(text.slice(i, i + maxSize));
    }
    return parts;
  }

  const sep = SEPARATORS[sepIndex] ?? '';
  const pieces = text.split(sep).filter((p) => p.length > 0);
  if (pieces.length <= 1) {
    return splitRecursive(text, maxSize, sepIndex + 1);
  }

  const chunks: string[] = [];
  let current = '';

  for (const piece of pieces) {
    const candidate = current ? `${current}${sep}${piece}` : piece;
    if (candidate.length <= maxSize) {
      current = candidate;
    } else {
      if (current) chunks.push(current);
      if (piece.length > maxSize) {
        chunks.push(...splitRecursive(piece, maxSize, sepIndex + 1));
        current = '';
      } else {
        current = piece;
      }
    }
  }

  if (current) chunks.push(current);
  return chunks;
}

export class RecursiveChunker implements ChunkingStrategyPort {
  readonly id = 'recursive' as const;

  chunk(
    text: string,
    config: ChunkingConfig,
    baseMetadata: Record<string, unknown> = {}
  ): TextChunk[] {
    const normalized = text.trim();
    if (!normalized) return [];

    const rawParts = splitRecursive(normalized, config.chunkSize);
    const overlap = Math.min(config.chunkOverlap, Math.floor(config.chunkSize / 2));

    return rawParts.map((part, idx) => {
      let content = part.trim();
      if (idx > 0 && overlap > 0) {
        const prev = rawParts[idx - 1] ?? '';
        const tail = prev.slice(Math.max(0, prev.length - overlap)).trim();
        if (tail && !content.startsWith(tail)) {
          content = `${tail}\n${content}`;
        }
      }
      return {
        index: idx,
        text: content,
        metadata: { ...baseMetadata, chunkStrategy: this.id },
      };
    });
  }
}
