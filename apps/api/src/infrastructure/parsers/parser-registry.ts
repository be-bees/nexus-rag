import path from 'node:path';
import type { DocumentParserPort, ParsedDocument } from '../../domain/ports/parser.port.js';
import { PdfDocumentParser } from './pdf-parser.js';
import { TextDocumentParser } from './text-parser.js';

const BLOCKED_EXECUTABLE_EXTS = new Set([
  '.js',
  '.mjs',
  '.cjs',
  '.jsx',
  '.html',
  '.htm',
  '.svg',
  '.xml',
  '.exe',
  '.dll',
  '.bat',
  '.cmd',
  '.ps1',
  '.sh',
  '.vbs',
]);

export class ParserRegistry {
  private readonly parsers: DocumentParserPort[];

  constructor(parsers?: DocumentParserPort[]) {
    this.parsers = parsers ?? [new PdfDocumentParser(), new TextDocumentParser()];
  }

  register(parser: DocumentParserPort): void {
    this.parsers.unshift(parser);
  }

  async parse(buffer: Buffer, filename: string, mimeType: string): Promise<ParsedDocument> {
    const ext = path.extname(filename).toLowerCase();
    if (BLOCKED_EXECUTABLE_EXTS.has(ext)) {
      throw new Error(
        `Security policy blocked "${filename}": active script or executable file type (${ext}) is not allowed.`
      );
    }

    const matched = this.parsers.find((p) => p.supports(filename, mimeType));
    if (!matched) {
      throw new Error(
        `Unsupported file format for "${filename}" (${mimeType}). Supported: PDF, TXT, MD, JSON, CSV, VTT/SRT, YAML, SQL, and vetted source docs.`
      );
    }
    return matched.parse(buffer, filename, mimeType);
  }
}
