export interface ParsedDocument {
  text: string;
  metadata: Record<string, unknown>;
}

export interface DocumentParserPort {
  readonly name: string;
  supports(filename: string, mimeType: string): boolean;
  parse(buffer: Buffer, filename: string, mimeType: string): Promise<ParsedDocument>;
}
