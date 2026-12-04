import type { LLMConfig } from '@nexus-rag/shared';
import type {
  LLMGenerationResult,
  LLMMessage,
  LLMProviderPort,
  LLMToolCall,
  LLMToolSpec,
  LLMToolTurnResult,
} from '../../domain/ports/llm.port.js';

interface AnthropicContentBlock {
  type: string;
  text?: string;
  id?: string;
  name?: string;
  input?: Record<string, unknown>;
}

interface AnthropicResponse {
  content?: AnthropicContentBlock[];
  usage?: { input_tokens?: number; output_tokens?: number };
  model?: string;
}

function toAnthropicMessages(messages: LLMMessage[]): Array<{ role: 'user' | 'assistant'; content: unknown }> {
  const out: Array<{ role: 'user' | 'assistant'; content: unknown }> = [];

  for (const m of messages) {
    if (m.role === 'system') continue;

    if (m.role === 'tool') {
      const block = {
        type: 'tool_result',
        tool_use_id: m.toolCallId ?? 'tool-call',
        content: m.content,
      };
      const prev = out[out.length - 1];
      if (prev && prev.role === 'user' && Array.isArray(prev.content)) {
        (prev.content as unknown[]).push(block);
      } else {
        out.push({ role: 'user', content: [block] });
      }
      continue;
    }

    if (m.role === 'assistant' && m.toolCalls && m.toolCalls.length > 0) {
      const blocks: unknown[] = [];
      if (m.content) blocks.push({ type: 'text', text: m.content });
      for (const tc of m.toolCalls) {
        blocks.push({ type: 'tool_use', id: tc.id, name: tc.name, input: tc.arguments });
      }
      out.push({ role: 'assistant', content: blocks });
      continue;
    }

    out.push({ role: m.role, content: m.content });
  }

  return out;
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
        messages: toAnthropicMessages(messages),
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

  async generateWithTools(
    messages: LLMMessage[],
    tools: LLMToolSpec[],
    config: LLMConfig
  ): Promise<LLMToolTurnResult> {
    const apiKey = config.apiKey?.trim();
    if (!apiKey) {
      throw new Error('Missing API key for Anthropic Claude.');
    }

    const baseUrl = (config.baseUrl?.trim() || 'https://api.anthropic.com/v1').replace(/\/+$/, '');
    const system = messages
      .filter((m) => m.role === 'system')
      .map((m) => m.content)
      .join('\n\n');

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
        tools: tools.map((t) => ({
          name: t.name,
          description: t.description,
          input_schema: t.inputSchema,
        })),
        messages: toAnthropicMessages(messages),
      }),
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`Anthropic tool-call error (${response.status}): ${errorText.slice(0, 400)}`);
    }

    const data = (await response.json()) as AnthropicResponse;
    const content =
      data.content?.filter((c) => c.type === 'text').map((c) => c.text ?? '').join('')?.trim() ?? '';

    const toolCalls: LLMToolCall[] = (data.content ?? [])
      .filter((c) => c.type === 'tool_use' && Boolean(c.name))
      .map((c) => ({
        id: c.id ?? 'tool-use',
        name: c.name!,
        arguments: c.input ?? {},
      }));

    const promptTokens = data.usage?.input_tokens;
    const completionTokens = data.usage?.output_tokens;
    return {
      content,
      toolCalls,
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
