import crypto from 'node:crypto';
import type { LLMConfig, LLMProviderId } from '@nexus-rag/shared';
import type {
  LLMGenerationResult,
  LLMMessage,
  LLMProviderPort,
  LLMToolCall,
  LLMToolSpec,
  LLMToolTurnResult,
} from '../../domain/ports/llm.port.js';

interface OpenAIChatCompletionResponse {
  choices?: Array<{
    message?: {
      content?: string | null;
      tool_calls?: Array<{
        id?: string;
        type?: string;
        function?: { name?: string; arguments?: string };
      }>;
    };
    delta?: { content?: string };
  }>;
  usage?: {
    prompt_tokens?: number;
    completion_tokens?: number;
    total_tokens?: number;
  };
  model?: string;
}

function toOpenAIMessages(messages: LLMMessage[]): Array<Record<string, unknown>> {
  return messages.map((m) => {
    if (m.role === 'tool') {
      return {
        role: 'tool',
        tool_call_id: m.toolCallId ?? 'tool-call',
        content: m.content,
      };
    }
    if (m.role === 'assistant' && m.toolCalls && m.toolCalls.length > 0) {
      return {
        role: 'assistant',
        content: m.content || null,
        tool_calls: m.toolCalls.map((tc) => ({
          id: tc.id,
          type: 'function',
          function: {
            name: tc.name,
            arguments: JSON.stringify(tc.arguments),
          },
        })),
      };
    }
    return { role: m.role, content: m.content };
  });
}

function safeParseJsonArgs(raw?: string): Record<string, unknown> {
  if (!raw?.trim()) return {};
  try {
    const parsed = JSON.parse(raw) as unknown;
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : {};
  } catch {
    return {};
  }
}

/**
 * Shared adapter for any OpenAI-compatible Chat Completions endpoint
 * (Groq, OpenAI, OpenRouter, Together, vLLM, LM Studio).
 */
export class OpenAICompatibleLLMAdapter implements LLMProviderPort {
  constructor(
    public readonly id: LLMProviderId,
    private readonly defaultBaseUrl: string
  ) {}

  async generate(
    messages: LLMMessage[],
    config: LLMConfig,
    onToken?: (chunk: string) => void
  ): Promise<LLMGenerationResult> {
    const apiKey = config.apiKey?.trim();
    if (!apiKey) {
      throw new Error(
        `Missing API key for LLM provider "${this.id}". Add it in .env or in the Engine Config drawer.`
      );
    }

    const baseUrl = (config.baseUrl?.trim() || this.defaultBaseUrl).replace(/\/+$/, '');
    const endpoint = `${baseUrl}/chat/completions`;
    const stream = Boolean(onToken);

    const response = await fetch(endpoint, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        model: config.model,
        messages: toOpenAIMessages(messages),
        temperature: config.temperature,
        max_tokens: config.maxTokens,
        stream,
      }),
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`${this.id} LLM error (${response.status}): ${errorText.slice(0, 400)}`);
    }

    if (!stream || !response.body) {
      const data = (await response.json()) as OpenAIChatCompletionResponse;
      const content = data.choices?.[0]?.message?.content?.trim() ?? '';
      return {
        content,
        promptTokens: data.usage?.prompt_tokens,
        completionTokens: data.usage?.completion_tokens,
        totalTokens: data.usage?.total_tokens,
        modelUsed: data.model ?? config.model,
      };
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let fullContent = '';
    let modelUsed = config.model;
    let usage: OpenAIChatCompletionResponse['usage'];

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const lines = buffer.split('\n');
      buffer = lines.pop() ?? '';

      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line.startsWith('data:')) continue;
        const payload = line.slice(5).trim();
        if (payload === '[DONE]') continue;
        try {
          const parsed = JSON.parse(payload) as OpenAIChatCompletionResponse;
          if (parsed.model) modelUsed = parsed.model;
          if (parsed.usage) usage = parsed.usage;
          const delta = parsed.choices?.[0]?.delta?.content;
          if (delta) {
            fullContent += delta;
            onToken?.(delta);
          }
        } catch {
          // Ignore partial SSE keep-alive frames
        }
      }
    }

    return {
      content: fullContent.trim(),
      promptTokens: usage?.prompt_tokens,
      completionTokens: usage?.completion_tokens,
      totalTokens: usage?.total_tokens,
      modelUsed,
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
        `Missing API key for LLM provider "${this.id}". Add it in .env or in the Engine Config drawer.`
      );
    }

    const baseUrl = (config.baseUrl?.trim() || this.defaultBaseUrl).replace(/\/+$/, '');
    const response = await fetch(`${baseUrl}/chat/completions`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        model: config.model,
        messages: toOpenAIMessages(messages),
        tools: tools.map((t) => ({
          type: 'function',
          function: {
            name: t.name,
            description: t.description,
            parameters: t.inputSchema,
          },
        })),
        tool_choice: 'auto',
        temperature: config.temperature,
        max_tokens: config.maxTokens,
      }),
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`${this.id} tool-call error (${response.status}): ${errorText.slice(0, 400)}`);
    }

    const data = (await response.json()) as OpenAIChatCompletionResponse;
    const msg = data.choices?.[0]?.message;
    const toolCalls: LLMToolCall[] = (msg?.tool_calls ?? [])
      .filter((tc) => Boolean(tc.function?.name))
      .map((tc) => ({
        id: tc.id || crypto.randomUUID(),
        name: tc.function!.name!,
        arguments: safeParseJsonArgs(tc.function?.arguments),
      }));

    return {
      content: msg?.content?.trim() ?? '',
      toolCalls,
      promptTokens: data.usage?.prompt_tokens,
      completionTokens: data.usage?.completion_tokens,
      totalTokens: data.usage?.total_tokens,
      modelUsed: data.model ?? config.model,
    };
  }
}
