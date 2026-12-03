import type { DocumentParserPort, ParsedDocument } from '../../domain/ports/parser.port.js';
import { PdfDocumentParser } from './pdf-parser.js';
import { TextDocumentParser } from './text-parser.js';

export class ParserRegistry {
  private readonly parsers: DocumentParserPort[];

  constructor(parsers?: DocumentParserPort[]) {
    this.parsers = parsers ?? [new PdfDocumentParser(), new TextDocumentParser()];
  }

  register(parser: DocumentParserPort): void {
    this.parsers.unshift(parser);
  }

  async parse(buffer: Buffer, filename: string, mimeType: string): Promise<ParsedDocument> {
    const matched = this.parsers.find((p) => p.supports(filename, mimeType));
    if (!matched) {
      throw new Error(
        `Unsupported file format for "${filename}" (${mimeType}). Supported: PDF, TXT, MD, JSON, CSV, VTT/SRT, and source code files.`
      );
    }
    return matched.parse(buffer, filename, mimeType);
  }
}
