import type {
  ChatMessage,
  ChunkingStrategyId,
  DocumentRecord,
  DomainProfile,
  EmbeddingProviderId,
  EvalCase,
  EvalSummary,
  LLMProviderId,
  ProviderPreset,
  QueryResponse,
  RetrievalMode,
  RuntimePipelineConfig,
  VectorStoreId,
  Workspace,
} from '@nexus-rag/shared';

export interface SampleDatasetSummary {
  id: string;
  title: string;
  profileId: string;
  filename: string;
  chunkingStrategy: ChunkingStrategyId;
  description: string;
  sampleQuestions: string[];
  sampleEvalCases: EvalCase[];
}

export interface ProviderProbeResult {
  llm: { ok: boolean; provider: string; model?: string; latencyMs: number; detail: string };
  embedding: {
    ok: boolean;
    provider: string;
    model?: string;
    dimensions?: number;
    latencyMs: number;
    detail: string;
  };
  vectorStore: {
    ok: boolean;
    provider: string;
    totalVectors?: number;
    dimensions?: number;
    latencyMs: number;
    detail: string;
  };
}

export interface PineconeIndexSummary {
  name: string;
  host: string;
  dimension?: number;
  metric?: string;
  hasSchema?: boolean;
}

export interface CatalogResponse {
  llmProviders: ProviderPreset<LLMProviderId>[];
  embeddingProviders: ProviderPreset<EmbeddingProviderId>[];
  vectorStores: Array<{ id: VectorStoreId; label: string; description: string }>;
  chunkingStrategies: Array<{ id: ChunkingStrategyId; label: string; description: string }>;
  retrievalModes: Array<{ id: RetrievalMode; label: string; description: string }>;
  pineconeIndexes?: PineconeIndexSummary[];
  defaultConfig: RuntimePipelineConfig;
  serverKeyAvailability: {
    groq: boolean;
    gemini: boolean;
    openai: boolean;
    anthropic: boolean;
    pinecone: boolean;
  };
}

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? '';

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    credentials: 'include',
    headers: {
      ...(init?.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }),
      ...init?.headers,
    },
  });
  const data = (await res.json().catch(() => ({}))) as T & { error?: string };
  if (!res.ok) {
    throw new Error(data.error || `Request failed (${res.status})`);
  }
  return data;
}

export const apiClient = {
  getAuthStatus: () => requestJson<{ enabled: boolean; authenticated: boolean }>('/api/auth/status'),
  loginWithPasscode: (passcode: string) =>
    requestJson<{ authenticated: boolean }>('/api/auth/login', {
      method: 'POST',
      body: JSON.stringify({ passcode }),
    }),
  logout: () =>
    requestJson<{ authenticated: boolean }>('/api/auth/logout', {
      method: 'POST',
      body: JSON.stringify({}),
    }),
  getCatalog: () => requestJson<CatalogResponse>('/api/catalog'),
  listProfiles: () => requestJson<{ profiles: DomainProfile[] }>('/api/profiles'),
  createProfile: (profile: DomainProfile) =>
    requestJson<{ profile: DomainProfile }>('/api/profiles', {
      method: 'POST',
      body: JSON.stringify(profile),
    }),
  deleteProfile: (id: string) =>
    requestJson<{ deleted: boolean }>(`/api/profiles/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),
  listWorkspaces: () => requestJson<{ workspaces: Workspace[] }>('/api/workspaces'),
  syncWorkspaces: (payload: {
    knownWorkspaces?: Array<{ id: string; name: string; profileId: string }>;
    activeWorkspaceId?: string;
    config?: RuntimePipelineConfig;
  }) =>
    requestJson<{
      workspaces: Workspace[];
      recoveredDocuments: number;
      namespacesChecked: string[];
    }>('/api/workspaces/sync', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  createWorkspace: (name: string, profileId: string) =>
    requestJson<{ workspace: Workspace }>('/api/workspaces', {
      method: 'POST',
      body: JSON.stringify({ name, profileId }),
    }),
  updateWorkspace: (id: string, patch: { name?: string; profileId?: string }) =>
    requestJson<{ workspace: Workspace }>(`/api/workspaces/${encodeURIComponent(id)}`, {
      method: 'PATCH',
      body: JSON.stringify(patch),
    }),
  deleteWorkspace: (id: string) =>
    requestJson<{ deleted: boolean }>(`/api/workspaces/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),
  listDocuments: (workspaceId: string) =>
    requestJson<{ documents: DocumentRecord[] }>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/documents`
    ),
  deleteDocument: (workspaceId: string, docId: string, pineconeIndexName?: string) => {
    const q = pineconeIndexName
      ? `?pineconeIndexName=${encodeURIComponent(pineconeIndexName)}`
      : '';
    return requestJson<{ deleted: boolean }>(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/documents/${encodeURIComponent(docId)}${q}`,
      { method: 'DELETE' }
    );
  },
  getVectorStats: (workspaceId: string, config: RuntimePipelineConfig) =>
    requestJson<{
      stats: { provider: string; totalVectors: number; dimensions?: number; details?: string };
    }>(`/api/workspaces/${encodeURIComponent(workspaceId)}/stats`, {
      method: 'POST',
      body: JSON.stringify({ config }),
    }),
  ingestFile: (workspaceId: string, file: File, config: RuntimePipelineConfig) => {
    const form = new FormData();
    form.append('workspaceId', workspaceId);
    form.append('config', JSON.stringify(config));
    form.append('file', file);
    return requestJson<{
      document: DocumentRecord;
      chunksCreated: number;
      cachedEmbeddings: number;
      durationMs: number;
    }>('/api/ingest', { method: 'POST', body: form });
  },
  ingestText: (
    workspaceId: string,
    filename: string,
    content: string,
    config: RuntimePipelineConfig
  ) =>
    requestJson<{
      document: DocumentRecord;
      chunksCreated: number;
      cachedEmbeddings: number;
      durationMs: number;
    }>('/api/ingest/text', {
      method: 'POST',
      body: JSON.stringify({ workspaceId, filename, content, config }),
    }),
  runEval: (
    workspaceId: string,
    profileId: string,
    cases: EvalCase[],
    config: RuntimePipelineConfig
  ) =>
    requestJson<EvalSummary>('/api/eval', {
      method: 'POST',
      body: JSON.stringify({ workspaceId, profileId, cases, config }),
    }),
  clearCache: () => requestJson<{ cleared: boolean }>('/api/cache/clear', { method: 'POST' }),
  listSamples: () => requestJson<{ samples: SampleDatasetSummary[] }>('/api/samples'),
  seedSample: (workspaceId: string, sampleId: string, config: RuntimePipelineConfig) =>
    requestJson<{
      document: DocumentRecord;
      chunksCreated: number;
      embeddingFallbackReason?: string;
      sample: { id: string; profileId: string; sampleEvalCases: EvalCase[] };
    }>(`/api/workspaces/${encodeURIComponent(workspaceId)}/seed-sample`, {
      method: 'POST',
      body: JSON.stringify({ sampleId, config }),
    }),
  probeProviders: (workspaceId: string, config: RuntimePipelineConfig) =>
    requestJson<ProviderProbeResult>('/api/providers/probe', {
      method: 'POST',
      body: JSON.stringify({ workspaceId, config }),
    }),
  discoverModels: (
    kind: 'llm' | 'embedding',
    provider: string,
    apiKey?: string,
    baseUrl?: string
  ) =>
    requestJson<{ provider: string; kind: 'llm' | 'embedding'; models: string[] }>(
      '/api/providers/models',
      {
        method: 'POST',
        body: JSON.stringify({ kind, provider, apiKey, baseUrl }),
      }
    ),
  listPineconeIndexes: (pineconeApiKey?: string) =>
    requestJson<{ indexes: PineconeIndexSummary[] }>('/api/providers/pinecone/indexes', {
      method: 'POST',
      body: JSON.stringify({ pineconeApiKey }),
    }),
  createPineconeIndex: (name: string, dimension: number, pineconeApiKey?: string) =>
    requestJson<{ index: PineconeIndexSummary }>('/api/providers/pinecone/create-index', {
      method: 'POST',
      body: JSON.stringify({ name, dimension, pineconeApiKey }),
    }),

  async streamQuery(
    params: {
      workspaceId: string;
      question: string;
      profileId: string;
      history: ChatMessage[];
      config: RuntimePipelineConfig;
    },
    onToken: (token: string) => void
  ): Promise<QueryResponse> {
    const res = await fetch(`${API_BASE}/api/query/stream`, {
      method: 'POST',
      credentials: 'include',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
    });

    if (!res.ok || !res.body) {
      const errBody = await res.text();
      throw new Error(errBody || `Query failed (${res.status})`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let finalResponse: QueryResponse | undefined;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split('\n\n');
      buffer = frames.pop() ?? '';

      for (const frame of frames) {
        const lines = frame.split('\n');
        let eventName = 'message';
        let dataStr = '';
        for (const line of lines) {
          if (line.startsWith('event:')) eventName = line.slice(6).trim();
          else if (line.startsWith('data:')) dataStr += line.slice(5).trim();
        }
        if (!dataStr) continue;
        const parsed = JSON.parse(dataStr) as Record<string, unknown>;
        if (eventName === 'token' && typeof parsed.token === 'string') {
          onToken(parsed.token);
        } else if (eventName === 'done') {
          finalResponse = parsed as unknown as QueryResponse;
        } else if (eventName === 'error') {
          throw new Error(String(parsed.error ?? 'Streaming error'));
        }
      }
    }

    if (!finalResponse) {
      throw new Error('Stream ended without final response payload.');
    }
    return finalResponse;
  },
};
