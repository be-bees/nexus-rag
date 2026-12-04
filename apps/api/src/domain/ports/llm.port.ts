import type { LLMConfig, LLMProviderId } from '@nexus-rag/shared';

export interface LLMToolCall {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
  /** Opaque provider reasoning token (e.g. Gemini 3.x thoughtSignature) required on multi-turn tool replay. */
  thoughtSignature?: string;
}

export interface LLMMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string;
  toolCalls?: LLMToolCall[];
  toolCallId?: string;
  toolName?: string;
}

export interface LLMToolSpec {
  name: string;
  description: string;
  inputSchema: Record<string, unknown>;
}

export interface LLMGenerationResult {
  content: string;
  promptTokens?: number;
  completionTokens?: number;
  totalTokens?: number;
  modelUsed: string;
}

export interface LLMToolTurnResult extends LLMGenerationResult {
  toolCalls: LLMToolCall[];
}

export interface LLMProviderPort {
  readonly id: LLMProviderId;
  generate(
    messages: LLMMessage[],
    config: LLMConfig,
    onToken?: (chunk: string) => void
  ): Promise<LLMGenerationResult>;
  generateWithTools?(
    messages: LLMMessage[],
    tools: LLMToolSpec[],
    config: LLMConfig
  ): Promise<LLMToolTurnResult>;
}
