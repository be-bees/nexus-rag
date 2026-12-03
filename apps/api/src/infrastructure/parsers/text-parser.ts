import path from 'node:path';
import type { DocumentParserPort, ParsedDocument } from '../../domain/ports/parser.port.js';

const SUPPORTED_TEXT_EXTS = new Set([
  '.txt',
  '.md',
  '.markdown',
  '.json',
  '.csv',
  '.tsv',
  '.vtt',
  '.srt',
  '.log',
  '.yaml',
  '.yml',
  '.ts',
  '.tsx',
  '.py',
  '.go',
  '.rs',
  '.java',
  '.sql',
]);

export class TextDocumentParser implements DocumentParserPort {
  readonly name = 'text';

  supports(filename: string, mimeType: string): boolean {
    const ext = path.extname(filename).toLowerCase();
    // Only allow safe plain-text MIME types or explicitly vetted extensions (exclude text/html, text/javascript)
    if (mimeType === 'text/plain' || mimeType === 'text/markdown' || mimeType === 'text/csv' || mimeType === 'application/json') {
      return !ext || SUPPORTED_TEXT_EXTS.has(ext);
    }
    return SUPPORTED_TEXT_EXTS.has(ext);
  }

  async parse(buffer: Buffer, filename: string): Promise<ParsedDocument> {
    if (buffer.includes(0)) {
      throw new Error(`Rejected "${filename}": binary null bytes detected in text upload.`);
    }

    const ext = path.extname(filename).toLowerCase();
    let text = buffer.toString('utf8').replace(/\r\n/g, '\n').trim();

    // Normalize JSON files into readable pretty text so chunkers split cleanly
    if (ext === '.json') {
      try {
        text = JSON.stringify(JSON.parse(text), null, 2);
      } catch {
        // Keep raw text if malformed JSON
      }
    }

    return {
      text,
      metadata: {
        parser: this.name,
        filename,
        extension: ext || '.txt',
      },
    };
  }
}
