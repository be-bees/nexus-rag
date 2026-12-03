import { describe, expect, it } from 'vitest';
import {
  BUILT_IN_DOMAIN_PROFILES,
  LLM_PROVIDER_CATALOG,
  RuntimePipelineConfigSchema,
} from './index.js';

describe('shared schemas & dynamic catalogs', () => {
  it('provides valid defaults for RuntimePipelineConfigSchema', () => {
    const parsed = RuntimePipelineConfigSchema.parse({});
    expect(parsed.llm.provider).toBe('groq');
    expect(parsed.embedding.provider).toBe('gemini');
    expect(parsed.vectorStore.provider).toBe('local');
    expect(parsed.retrieval.mode).toBe('hybrid');
    expect(parsed.retrieval.strictGrounding).toBe(true);
  });

  it('exposes built-in extensible domain profiles and provider catalogs', () => {
    expect(BUILT_IN_DOMAIN_PROFILES.length).toBeGreaterThanOrEqual(4);
    expect(LLM_PROVIDER_CATALOG.some((p) => p.id === 'groq')).toBe(true);
    expect(LLM_PROVIDER_CATALOG.some((p) => p.id === 'openai-compat')).toBe(true);
  });
});
