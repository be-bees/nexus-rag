import type { LLMConfig } from '@nexus-rag/shared';
import type { LLMGenerationResult, LLMMessage, LLMProviderPort } from '../../domain/ports/llm.port.js';

interface AnthropicResponse {
  content?: Array<{ type: string; text?: string }>;
  usage?: { input_tokens?: number; output_tokens?: number };
  model?: string;
}

export class AnthropicLLMAdapter implements LLMProviderPort {
  readonly id = 'anthropic' as const;

  async generate(
    messages: LLMMessage[],
    config: LLMConfig,
    onToken?: (chunk: string) => void
  ): Promise<LLMGenerationResult> {
    const apiKey = config.apiKey?.trim();
    if (!apiKey) {
      throw new Error('Missing API key for Anthropic Claude.');
    }

    const baseUrl = (config.baseUrl?.trim() || 'https://api.anthropic.com/v1').replace(/\/+$/, '');
    const system = messages
      .filter((m) => m.role === 'system')
      .map((m) => m.content)
      .join('\n\n');

    const chatMessages = messages
      .filter((m) => m.role !== 'system')
      .map((m) => ({ role: m.role, content: m.content }));

    const response = await fetch(`${baseUrl}/messages`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'x-api-key': apiKey,
        'anthropic-version': '2023-06-01',
      },
      body: JSON.stringify({
        model: config.model,
        max_tokens: config.maxTokens,
        temperature: config.temperature,
        ...(system ? { system } : {}),
        messages: chatMessages,
      }),
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`Anthropic error (${response.status}): ${errorText.slice(0, 400)}`);
    }

    const data = (await response.json()) as AnthropicResponse;
    const content =
      data.content?.filter((c) => c.type === 'text').map((c) => c.text ?? '').join('')?.trim() ?? '';

    if (onToken && content) {
      onToken(content);
    }

    const promptTokens = data.usage?.input_tokens;
    const completionTokens = data.usage?.output_tokens;
    return {
      content,
      promptTokens,
      completionTokens,
      totalTokens:
        promptTokens !== undefined && completionTokens !== undefined
          ? promptTokens + completionTokens
          : undefined,
      modelUsed: data.model ?? config.model,
    };
  }
}
