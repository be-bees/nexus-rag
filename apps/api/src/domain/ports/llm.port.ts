import type { LLMConfig, LLMProviderId } from '@nexus-rag/shared';

export interface LLMMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface LLMGenerationResult {
  content: string;
  promptTokens?: number;
  completionTokens?: number;
  totalTokens?: number;
  modelUsed: string;
}

export interface LLMProviderPort {
  readonly id: LLMProviderId;
  generate(
    messages: LLMMessage[],
    config: LLMConfig,
    onToken?: (chunk: string) => void
  ): Promise<LLMGenerationResult>;
}
