import { createRequire } from 'node:module';
import type { DocumentParserPort, ParsedDocument } from '../../domain/ports/parser.port.js';

const require = createRequire(import.meta.url);

interface PdfParseResult {
  text: string;
  numpages?: number;
  info?: Record<string, unknown>;
}

type PdfParseFn = (dataBuffer: Buffer) => Promise<PdfParseResult>;

/**
 * PDF parser using pdf-parse/lib/pdf-parse.js directly to bypass pdf-parse's
 * root index debug harness that attempts to read a non-existent test file in ESM.
 */
export class PdfDocumentParser implements DocumentParserPort {
  readonly name = 'pdf';

  supports(filename: string, mimeType: string): boolean {
    return mimeType === 'application/pdf' || filename.toLowerCase().endsWith('.pdf');
  }

  async parse(buffer: Buffer, filename: string): Promise<ParsedDocument> {
    const pdfParse = require('pdf-parse/lib/pdf-parse.js') as PdfParseFn;
    const result = await pdfParse(buffer);
    const cleaned = result.text.replace(/\r\n/g, '\n').replace(/\n{3,}/g, '\n\n').trim();
    return {
      text: cleaned,
      metadata: {
        parser: this.name,
        filename,
        pageCount: result.numpages ?? 1,
      },
    };
  }
}
