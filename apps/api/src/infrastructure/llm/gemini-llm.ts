import crypto from 'node:crypto';
import type { LLMConfig } from '@nexus-rag/shared';
import type {
  LLMGenerationResult,
  LLMMessage,
  LLMProviderPort,
  LLMToolCall,
  LLMToolSpec,
  LLMToolTurnResult,
} from '../../domain/ports/llm.port.js';

interface GeminiPart {
  text?: string;
  thoughtSignature?: string;
  thought_signature?: string;
  functionCall?: { name: string; args?: Record<string, unknown> };
  functionResponse?: { name: string; response: Record<string, unknown> };
}

function sanitizeGeminiParameters(
  schema: Record<string, unknown> | undefined
): Record<string, unknown> | undefined {
  if (!schema || typeof schema !== 'object') return undefined;
  const props = schema.properties;
  if (
    schema.type === 'object' &&
    (!props || typeof props !== 'object' || Object.keys(props as Record<string, unknown>).length === 0)
  ) {
    // Gemini rejects functionDeclarations with OBJECT type and empty properties: {}
    return undefined;
  }
  return schema;
}

interface GeminiGenerateResponse {
  candidates?: Array<{
    content?: { parts?: GeminiPart[] };
  }>;
  usageMetadata?: {
    promptTokenCount?: number;
    candidatesTokenCount?: number;
    totalTokenCount?: number;
  };
}

function resolveGeminiModel(rawModel: string): string {
  const cleaned = rawModel.replace(/^models\//, '');
  return cleaned === 'gemini-2.5-flash' || cleaned === 'gemini-2.0-flash'
    ? 'gemini-3.5-flash-lite'
    : cleaned;
}

function toGeminiContents(messages: LLMMessage[]): Array<{ role: string; parts: GeminiPart[] }> {
  const out: Array<{ role: string; parts: GeminiPart[] }> = [];

  for (const m of messages) {
    if (m.role === 'system') continue;

    if (m.role === 'tool') {
      const part: GeminiPart = {
        functionResponse: {
          name: m.toolName ?? 'tool',
          response: { result: m.content },
        },
      };
      const prev = out[out.length - 1];
      if (prev && prev.role === 'user' && prev.parts.some((p) => p.functionResponse)) {
        prev.parts.push(part);
      } else {
        out.push({ role: 'user', parts: [part] });
      }
      continue;
    }

    if (m.role === 'assistant') {
      const parts: GeminiPart[] = [];
      if (m.content) parts.push({ text: m.content });
      for (const tc of m.toolCalls ?? []) {
        parts.push({
          functionCall: { name: tc.name, args: tc.arguments },
          ...(tc.thoughtSignature ? { thoughtSignature: tc.thoughtSignature } : {}),
        });
      }
      if (parts.length > 0) {
        out.push({ role: 'model', parts });
      }
      continue;
    }

    out.push({ role: 'user', parts: [{ text: m.content }] });
  }

  return out;
}

export class GeminiLLMAdapter implements LLMProviderPort {
  readonly id = 'gemini' as const;

  async generate(
    messages: LLMMessage[],
    config: LLMConfig,
    onToken?: (chunk: string) => void
  ): Promise<LLMGenerationResult> {
    const apiKey = config.apiKey?.trim();
    if (!apiKey) {
      throw new Error(
        'Missing API key for Gemini LLM. Set GEMINI_API_KEY in .env or pass it in the Engine Config drawer.'
      );
    }

    const baseUrl = (
      config.baseUrl?.trim() || 'https://generativelanguage.googleapis.com/v1beta'
    ).replace(/\/+$/, '');
    const model = resolveGeminiModel(config.model);
    const endpoint = `${baseUrl}/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(apiKey)}`;

    const systemInstruction = messages
      .filter((m) => m.role === 'system')
      .map((m) => m.content)
      .join('\n\n');

    const response = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...(systemInstruction
          ? { systemInstruction: { parts: [{ text: systemInstruction }] } }
          : {}),
        contents: toGeminiContents(messages),
        generationConfig: {
          temperature: config.temperature,
          maxOutputTokens: config.maxTokens,
        },
      }),
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`Gemini LLM error (${response.status}): ${errorText.slice(0, 400)}`);
    }

    const data = (await response.json()) as GeminiGenerateResponse;
    const text =
      data.candidates?.[0]?.content?.parts?.map((p) => p.text ?? '').join('')?.trim() ?? '';

    if (onToken && text) {
      onToken(text);
    }

    return {
      content: text,
      promptTokens: data.usageMetadata?.promptTokenCount,
      completionTokens: data.usageMetadata?.candidatesTokenCount,
      totalTokens: data.usageMetadata?.totalTokenCount,
      modelUsed: model,
    };
  }

  async generateWithTools(
    messages: LLMMessage[],
    tools: LLMToolSpec[],
    config: LLMConfig
  ): Promise<LLMToolTurnResult> {
    const apiKey = config.apiKey?.trim();
    if (!apiKey) {
      throw new Error(
        'Missing API key for Gemini LLM. Set GEMINI_API_KEY in .env or pass it in the Engine Config drawer.'
      );
    }

    const baseUrl = (
      config.baseUrl?.trim() || 'https://generativelanguage.googleapis.com/v1beta'
    ).replace(/\/+$/, '');
    const model = resolveGeminiModel(config.model);
    const endpoint = `${baseUrl}/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(apiKey)}`;

    const systemInstruction = messages
      .filter((m) => m.role === 'system')
      .map((m) => m.content)
      .join('\n\n');

    const response = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...(systemInstruction
          ? { systemInstruction: { parts: [{ text: systemInstruction }] } }
          : {}),
        contents: toGeminiContents(messages),
        tools: [
          {
            functionDeclarations: tools.map((t) => {
              const parameters = sanitizeGeminiParameters(t.inputSchema);
              return {
                name: t.name,
                description: t.description,
                ...(parameters ? { parameters } : {}),
              };
            }),
          },
        ],
        generationConfig: {
          temperature: config.temperature,
          maxOutputTokens: config.maxTokens,
        },
      }),
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`Gemini tool-call error (${response.status}): ${errorText.slice(0, 400)}`);
    }

    const data = (await response.json()) as GeminiGenerateResponse;
    const parts = data.candidates?.[0]?.content?.parts ?? [];
    const text = parts
      .filter((p) => typeof p.text === 'string')
      .map((p) => p.text ?? '')
      .join('')
      .trim();

    const toolCalls: LLMToolCall[] = parts
      .filter((p) => Boolean(p.functionCall?.name))
      .map((p) => ({
        id: crypto.randomUUID(),
        name: p.functionCall!.name,
        arguments: p.functionCall!.args ?? {},
        ...((p.thoughtSignature ?? p.thought_signature)
          ? { thoughtSignature: p.thoughtSignature ?? p.thought_signature }
          : {}),
      }));

    return {
      content: text,
      toolCalls,
      promptTokens: data.usageMetadata?.promptTokenCount,
      completionTokens: data.usageMetadata?.candidatesTokenCount,
      totalTokens: data.usageMetadata?.totalTokenCount,
      modelUsed: model,
    };
  }
}
