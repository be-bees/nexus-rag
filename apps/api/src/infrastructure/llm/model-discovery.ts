import type { EmbeddingProviderId, LLMProviderId } from '@nexus-rag/shared';

interface OpenAIModelListResponse {
  data?: Array<{ id: string; active?: boolean }>;
}

interface GeminiModelListResponse {
  models?: Array<{
    name: string;
    supportedGenerationMethods?: string[];
  }>;
}

interface OllamaTagsResponse {
  models?: Array<{ name: string }>;
}

const EXCLUDED_CHAT_MODEL_PATTERN =
  /whisper|tts|audio|guard|embed|moderation|dall-e|image|vision-preview|transcribe/i;

export async function discoverLlmModels(
  provider: LLMProviderId,
  apiKey?: string,
  baseUrl?: string
): Promise<string[]> {
  try {
    if (provider === 'groq' || provider === 'openai-compat') {
      if (!apiKey?.trim()) return [];
      const base = (
        baseUrl?.trim() ||
        (provider === 'groq' ? 'https://api.groq.com/openai/v1' : 'https://api.openai.com/v1')
      ).replace(/\/+$/, '');
      const res = await fetch(`${base}/models`, {
        headers: { Authorization: `Bearer ${apiKey.trim()}` },
        signal: AbortSignal.timeout(5000),
      });
      if (!res.ok) return [];
      const data = (await res.json()) as OpenAIModelListResponse;
      return (data.data ?? [])
        .filter((m) => m.active !== false && !EXCLUDED_CHAT_MODEL_PATTERN.test(m.id))
        .map((m) => m.id)
        .sort((a, b) => a.localeCompare(b));
    }

    if (provider === 'gemini') {
      if (!apiKey?.trim()) return [];
      const base = (
        baseUrl?.trim() || 'https://generativelanguage.googleapis.com/v1beta'
      ).replace(/\/+$/, '');
      const res = await fetch(`${base}/models?key=${encodeURIComponent(apiKey.trim())}`, {
        signal: AbortSignal.timeout(5000),
      });
      if (!res.ok) return [];
      const data = (await res.json()) as GeminiModelListResponse;
      return (data.models ?? [])
        .filter((m) => m.supportedGenerationMethods?.includes('generateContent'))
        .map((m) => m.name.replace(/^models\//, ''))
        .filter((id) => !/embedding|imagen|veo|aqa/i.test(id))
        .sort((a, b) => b.localeCompare(a));
    }

    if (provider === 'ollama') {
      const base = (baseUrl?.trim() || 'http://localhost:11434').replace(/\/+$/, '');
      const res = await fetch(`${base}/api/tags`, { signal: AbortSignal.timeout(3000) });
      if (!res.ok) return [];
      const data = (await res.json()) as OllamaTagsResponse;
      return (data.models ?? []).map((m) => m.name);
    }

    return [];
  } catch {
    return [];
  }
}

export async function discoverEmbeddingModels(
  provider: EmbeddingProviderId,
  apiKey?: string,
  baseUrl?: string
): Promise<string[]> {
  try {
    if (provider === 'gemini') {
      if (!apiKey?.trim()) return [];
      const base = (
        baseUrl?.trim() || 'https://generativelanguage.googleapis.com/v1beta'
      ).replace(/\/+$/, '');
      const res = await fetch(`${base}/models?key=${encodeURIComponent(apiKey.trim())}`, {
        signal: AbortSignal.timeout(5000),
      });
      if (!res.ok) return [];
      const data = (await res.json()) as GeminiModelListResponse;
      return (data.models ?? [])
        .filter((m) => m.supportedGenerationMethods?.includes('embedContent'))
        .map((m) => m.name.replace(/^models\//, ''));
    }

    if (provider === 'openai-compat') {
      if (!apiKey?.trim()) return [];
      const base = (baseUrl?.trim() || 'https://api.openai.com/v1').replace(/\/+$/, '');
      const res = await fetch(`${base}/models`, {
        headers: { Authorization: `Bearer ${apiKey.trim()}` },
        signal: AbortSignal.timeout(5000),
      });
      if (!res.ok) return [];
      const data = (await res.json()) as OpenAIModelListResponse;
      return (data.data ?? [])
        .map((m) => m.id)
        .filter((id) => /embed/i.test(id));
    }

    if (provider === 'ollama') {
      const base = (baseUrl?.trim() || 'http://localhost:11434').replace(/\/+$/, '');
      const res = await fetch(`${base}/api/tags`, { signal: AbortSignal.timeout(3000) });
      if (!res.ok) return [];
      const data = (await res.json()) as OllamaTagsResponse;
      return (data.models ?? []).map((m) => m.name);
    }

    return [];
  } catch {
    return [];
  }
}

const PREFERRED_GROQ_ORDER = [
  'llama-3.3-70b-versatile',
  'openai/gpt-oss-120b',
  'llama-3.1-8b-instant',
  'openai/gpt-oss-20b',
  'qwen/qwen3-32b',
];

const PREFERRED_GEMINI_ORDER = [
  'gemini-3.5-flash-lite',
  'gemini-3.5-flash',
  'gemini-3.0-flash',
  'gemini-2.5-flash-lite',
];

export function pickBestAvailableModel(
  provider: LLMProviderId,
  liveModels: string[],
  fallbackModel: string
): string {
  if (liveModels.length === 0) return fallbackModel;
  if (liveModels.includes(fallbackModel)) return fallbackModel;

  const preferred =
    provider === 'groq'
      ? PREFERRED_GROQ_ORDER
      : provider === 'gemini'
        ? PREFERRED_GEMINI_ORDER
        : [];
  for (const candidate of preferred) {
    if (liveModels.includes(candidate)) return candidate;
  }
  return liveModels[0]!;
}
