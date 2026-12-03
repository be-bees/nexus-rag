import type { LLMConfig } from '@nexus-rag/shared';
import type { LLMGenerationResult, LLMMessage, LLMProviderPort } from '../../domain/ports/llm.port.js';

interface GeminiGenerateResponse {
  candidates?: Array<{
    content?: { parts?: Array<{ text?: string }> };
  }>;
  usageMetadata?: {
    promptTokenCount?: number;
    candidatesTokenCount?: number;
    totalTokenCount?: number;
  };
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
    const requestedModel = config.model.replace(/^models\//, '');
    // Backward compatibility: auto-upgrade retired Gemini Flash models to active gemini-3.5-flash-lite
    const model =
      requestedModel === 'gemini-2.5-flash' || requestedModel === 'gemini-2.0-flash'
        ? 'gemini-3.5-flash-lite'
        : requestedModel;
    const endpoint = `${baseUrl}/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(apiKey)}`;

    const systemInstruction = messages
      .filter((m) => m.role === 'system')
      .map((m) => m.content)
      .join('\n\n');

    const contents = messages
      .filter((m) => m.role !== 'system')
      .map((m) => ({
        role: m.role === 'assistant' ? 'model' : 'user',
        parts: [{ text: m.content }],
      }));

    const response = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...(systemInstruction
          ? { systemInstruction: { parts: [{ text: systemInstruction }] } }
          : {}),
        contents,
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
}
