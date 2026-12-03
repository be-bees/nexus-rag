import type { LLMProviderId } from '@nexus-rag/shared';
import type { LLMProviderPort } from '../../domain/ports/llm.port.js';
import { AnthropicLLMAdapter } from './anthropic-llm.js';
import { GeminiLLMAdapter } from './gemini-llm.js';
import { OllamaLLMAdapter } from './ollama-llm.js';
import { OpenAICompatibleLLMAdapter } from './openai-compat-llm.js';

export class LLMProviderRegistry {
  private readonly providers = new Map<LLMProviderId, LLMProviderPort>();

  constructor() {
    this.register(new OpenAICompatibleLLMAdapter('groq', 'https://api.groq.com/openai/v1'));
    this.register(new OpenAICompatibleLLMAdapter('openai-compat', 'https://api.openai.com/v1'));
    this.register(new GeminiLLMAdapter());
    this.register(new AnthropicLLMAdapter());
    this.register(new OllamaLLMAdapter());
  }

  register(provider: LLMProviderPort): void {
    this.providers.set(provider.id, provider);
  }

  get(id: LLMProviderId): LLMProviderPort {
    const provider = this.providers.get(id);
    if (!provider) {
      throw new Error(`Unsupported LLM provider "${id}"`);
    }
    return provider;
  }
}
