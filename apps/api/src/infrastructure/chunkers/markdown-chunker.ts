import type { ChunkingConfig } from '@nexus-rag/shared';
import type { ChunkingStrategyPort, TextChunk } from '../../domain/ports/chunker.port.js';
import { RecursiveChunker } from './recursive-chunker.js';

/**
 * Splits Markdown and source files along heading or top-level block boundaries
 * before falling back to recursive splitting for oversized sections.
 */
export class MarkdownCodeChunker implements ChunkingStrategyPort {
  readonly id = 'markdown' as const;
  private readonly fallback = new RecursiveChunker();

  chunk(
    text: string,
    config: ChunkingConfig,
    baseMetadata: Record<string, unknown> = {}
  ): TextChunk[] {
    const normalized = text.trim();
    if (!normalized) return [];

    const lines = normalized.split('\n');
    const sections: Array<{ heading?: string; body: string }> = [];
    let currentHeading: string | undefined;
    let buffer: string[] = [];

    const isBoundary = (line: string): boolean =>
      /^#{1,4}\s+/.test(line) ||
      /^(export\s+)?(async\s+)?(function|class|interface|type)\s+/.test(line) ||
      /^(def|class)\s+/.test(line);

    for (const line of lines) {
      if (isBoundary(line) && buffer.join('\n').trim().length > 0) {
        sections.push({ heading: currentHeading, body: buffer.join('\n').trim() });
        currentHeading = line.trim().slice(0, 120);
        buffer = [line];
      } else {
        if (!currentHeading && isBoundary(line)) {
          currentHeading = line.trim().slice(0, 120);
        }
        buffer.push(line);
      }
    }
    if (buffer.length > 0) {
      sections.push({ heading: currentHeading, body: buffer.join('\n').trim() });
    }

    const out: TextChunk[] = [];
    for (const section of sections) {
      const subChunks =
        section.body.length <= config.chunkSize
          ? [{ index: 0, text: section.body, metadata: {} }]
          : this.fallback.chunk(section.body, config, baseMetadata);

      for (const sub of subChunks) {
        out.push({
          index: out.length,
          text: sub.text,
          metadata: {
            ...baseMetadata,
            chunkStrategy: this.id,
            ...(section.heading ? { sectionHeading: section.heading } : {}),
          },
        });
      }
    }

    return out;
  }
}
