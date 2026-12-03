import type { LLMProviderId } from '@nexus-rag/shared';

/**
 * Indicative per-1M-token USD pricing for observability.
 * Free tiers (Groq dev, Gemini free, Ollama local) are tracked at $0.000000
 * while still surfacing token counts for capacity planning.
 */
const MODEL_RATES_PER_1M: Record<string, { input: number; output: number }> = {
  'gpt-4o-mini': { input: 0.15, output: 0.6 },
  'gpt-4.1-mini': { input: 0.4, output: 1.6 },
  'gpt-4o': { input: 2.5, output: 10.0 },
  'claude-3-5-sonnet-latest': { input: 3.0, output: 15.0 },
  'claude-3-5-haiku-latest': { input: 0.8, output: 4.0 },
};

export function estimateCostUsd(
  provider: LLMProviderId,
  model: string,
  promptTokens?: number,
  completionTokens?: number
): number {
  if (provider === 'groq' || provider === 'ollama' || provider === 'gemini') {
    return 0;
  }
  const rate = MODEL_RATES_PER_1M[model];
  if (!rate || (promptTokens === undefined && completionTokens === undefined)) {
    return 0;
  }
  const inCost = ((promptTokens ?? 0) / 1_000_000) * rate.input;
  const outCost = ((completionTokens ?? 0) / 1_000_000) * rate.output;
  return Number((inCost + outCost).toFixed(6));
}
