import type { LLMConfig } from '@nexus-rag/shared';
import type { LLMGenerationResult, LLMMessage, LLMProviderPort } from '../../domain/ports/llm.port.js';

interface OllamaChatResponse {
  message?: { content?: string };
  model?: string;
  prompt_eval_count?: number;
  eval_count?: number;
}

export class OllamaLLMAdapter implements LLMProviderPort {
  readonly id = 'ollama' as const;

  async generate(
    messages: LLMMessage[],
    config: LLMConfig,
    onToken?: (chunk: string) => void
  ): Promise<LLMGenerationResult> {
    const baseUrl = (config.baseUrl?.trim() || 'http://localhost:11434').replace(/\/+$/, '');
    const response = await fetch(`${baseUrl}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: config.model,
        messages,
        stream: false,
        options: {
          temperature: config.temperature,
          num_predict: config.maxTokens,
        },
      }),
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`Ollama LLM error (${response.status}): ${errorText.slice(0, 400)}`);
    }

    const data = (await response.json()) as OllamaChatResponse;
    const content = data.message?.content?.trim() ?? '';
    if (onToken && content) {
      onToken(content);
    }

    return {
      content,
      promptTokens: data.prompt_eval_count,
      completionTokens: data.eval_count,
      totalTokens:
        data.prompt_eval_count !== undefined && data.eval_count !== undefined
          ? data.prompt_eval_count + data.eval_count
          : undefined,
      modelUsed: data.model ?? config.model,
    };
  }
}
