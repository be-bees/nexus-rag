import React, { useState } from 'react';
import type {
  EvalCase,
  EvalSummary,
  RuntimePipelineConfig,
  TelemetryTrace,
} from '@nexus-rag/shared';
import {
  Activity,
  CheckCircle2,
  Cpu,
  Database,
  FlaskConical,
  PlugZap,
  RefreshCw,
  Trash2,
  X,
  XCircle,
} from 'lucide-react';
import type {
  CatalogResponse,
  PineconeIndexSummary,
  ProviderProbeResult,
  SampleDatasetSummary,
} from '../api/client';

interface EngineDrawerProps {
  catalog: CatalogResponse;
  config: RuntimePipelineConfig;
  telemetry?: TelemetryTrace;
  samples: SampleDatasetSummary[];
  workspaceId: string;
  onCloseMobile: () => void;
  onChangeConfig: (next: RuntimePipelineConfig) => void;
  onResetConfig: () => void;
  onClearCache: () => Promise<void>;
  onCheckStoreStats: () => Promise<string>;
  onProbeProviders: () => Promise<ProviderProbeResult>;
  onDiscoverModels: (
    kind: 'llm' | 'embedding',
    provider: string,
    apiKey?: string,
    baseUrl?: string
  ) => Promise<string[]>;
  onFetchPineconeIndexes: (apiKey?: string) => Promise<PineconeIndexSummary[]>;
  onCreatePineconeIndex: (
    name: string,
    dimension: number,
    apiKey?: string
  ) => Promise<PineconeIndexSummary>;
  onRunEval: (cases: EvalCase[]) => Promise<EvalSummary>;
}

type DrawerTab = 'config' | 'telemetry' | 'eval';

const DEFAULT_EVAL_JSON = JSON.stringify(
  [
    {
      id: 'eval-grounded',
      question: 'What are the core technologies or findings described in the uploaded documents?',
      expectedKeywords: [],
      expectAbstention: false,
    },
    {
      id: 'eval-abstention',
      question: 'What is the secret Mars launch date of Project Unicorn-999?',
      expectedKeywords: [],
      expectAbstention: true,
    },
  ],
  null,
  2
);

export const EngineDrawer: React.FC<EngineDrawerProps> = ({
  catalog,
  config,
  telemetry,
  samples,
  onCloseMobile,
  onChangeConfig,
  onResetConfig,
  onClearCache,
  onCheckStoreStats,
  onProbeProviders,
  onDiscoverModels,
  onFetchPineconeIndexes,
  onCreatePineconeIndex,
  onRunEval,
}) => {
  const [tab, setTab] = useState<DrawerTab>('config');
  const [storeStatusMsg, setStoreStatusMsg] = useState<string>('');
  const [pineconeIndexes, setPineconeIndexes] = useState<PineconeIndexSummary[]>(
    catalog.pineconeIndexes ?? []
  );
  const [loadingIndexes, setLoadingIndexes] = useState(false);
  const [creatingIndex, setCreatingIndex] = useState(false);
  const [probeResult, setProbeResult] = useState<ProviderProbeResult | null>(null);
  const [probing, setProbing] = useState(false);
  const [fetchingLlmModels, setFetchingLlmModels] = useState(false);
  const [customLlmModelMode, setCustomLlmModelMode] = useState(false);
  const [liveModelNote, setLiveModelNote] = useState<string>('');
  const [evalJson, setEvalJson] = useState<string>(DEFAULT_EVAL_JSON);
  const [evalSummary, setEvalSummary] = useState<EvalSummary | null>(null);
  const [evalError, setEvalError] = useState<string>('');
  const [runningEval, setRunningEval] = useState(false);

  const handleProbe = async () => {
    setProbing(true);
    try {
      setProbeResult(await onProbeProviders());
    } finally {
      setProbing(false);
    }
  };

  const handleFetchLiveLlmModels = async () => {
    setFetchingLlmModels(true);
    setLiveModelNote('');
    try {
      const models = await onDiscoverModels(
        'llm',
        config.llm.provider,
        config.llm.apiKey,
        config.llm.baseUrl
      );
      if (models.length === 0) {
        setLiveModelNote('No live models returned (check API key or type a custom model ID).');
      } else {
        setLiveModelNote(`Loaded ${models.length} live ${config.llm.provider} models.`);
        if (!models.includes(config.llm.model)) {
          onChangeConfig({
            ...config,
            llm: { ...config.llm, model: models[0]! },
          });
        }
      }
    } finally {
      setFetchingLlmModels(false);
    }
  };

  const selectedLlmPreset = catalog.llmProviders.find((p) => p.id === config.llm.provider);
  const selectedEmbPreset = catalog.embeddingProviders.find(
    (p) => p.id === config.embedding.provider
  );

  const handleEval = async () => {
    setEvalError('');
    setRunningEval(true);
    try {
      const parsed = JSON.parse(evalJson) as EvalCase[];
      const res = await onRunEval(parsed);
      setEvalSummary(res);
    } catch (err) {
      setEvalError(err instanceof Error ? err.message : 'Eval failed');
    } finally {
      setRunningEval(false);
    }
  };

  const inputCls =
    'w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100';

  return (
    <>
      <div
        className="fixed inset-0 z-30 bg-black/50 backdrop-blur-sm lg:hidden"
        onClick={onCloseMobile}
      />

      <aside className="fixed inset-y-0 right-0 z-40 flex h-full w-[90vw] max-w-sm shrink-0 flex-col border-l border-slate-200 bg-white shadow-2xl dark:border-slate-800 dark:bg-slate-900 lg:static lg:w-96 lg:bg-white/90 lg:shadow-none lg:dark:bg-slate-900/70">
        {/* Tabs + Mobile Close */}
        <div className="flex items-center border-b border-slate-200 dark:border-slate-800">
          <div className="grid flex-1 grid-cols-3 text-xs font-medium">
            <button
              type="button"
              onClick={() => setTab('config')}
              className={`flex items-center justify-center gap-1.5 py-3 transition ${
                tab === 'config'
                  ? 'border-b-2 border-indigo-600 text-indigo-600 dark:border-indigo-500 dark:text-indigo-300'
                  : 'text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200'
              }`}
            >
              <Cpu className="h-3.5 w-3.5" /> Engine
            </button>
            <button
              type="button"
              onClick={() => setTab('telemetry')}
              className={`flex items-center justify-center gap-1.5 py-3 transition ${
                tab === 'telemetry'
                  ? 'border-b-2 border-indigo-600 text-indigo-600 dark:border-indigo-500 dark:text-indigo-300'
                  : 'text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200'
              }`}
            >
              <Activity className="h-3.5 w-3.5" /> Telemetry
            </button>
            <button
              type="button"
              onClick={() => setTab('eval')}
              className={`flex items-center justify-center gap-1.5 py-3 transition ${
                tab === 'eval'
                  ? 'border-b-2 border-indigo-600 text-indigo-600 dark:border-indigo-500 dark:text-indigo-300'
                  : 'text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200'
              }`}
            >
              <FlaskConical className="h-3.5 w-3.5" /> Evals
            </button>
          </div>
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close engine drawer"
            className="mr-2 rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-slate-800 lg:hidden"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-4 text-xs">
          {tab === 'config' && (
            <div className="space-y-5">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  Dynamic Plug-and-Play Config
                </span>
                <button
                  type="button"
                  onClick={onResetConfig}
                  className="inline-flex items-center gap-1 text-[11px] text-slate-500 hover:text-indigo-600 dark:text-slate-400 dark:hover:text-indigo-300"
                >
                  <RefreshCw className="h-3 w-3" /> Reset
                </button>
              </div>

              {/* Server Env Key Status + Live Probe */}
              <div className="space-y-2 rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-950/60">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-medium text-slate-700 dark:text-slate-300">
                    Server Env Keys
                  </span>
                  <button
                    type="button"
                    disabled={probing}
                    onClick={() => void handleProbe()}
                    className="inline-flex items-center gap-1 rounded-md bg-indigo-50 px-2 py-1 text-[11px] font-medium text-indigo-700 ring-1 ring-indigo-500/30 hover:bg-indigo-100 disabled:opacity-50 dark:bg-indigo-600/20 dark:text-indigo-300 dark:hover:bg-indigo-600/30"
                  >
                    <PlugZap className="h-3 w-3" />
                    {probing ? 'Probing...' : 'Probe Active Stack'}
                  </button>
                </div>
                <div className="flex flex-wrap gap-1.5 text-[10px]">
                  {Object.entries(catalog.serverKeyAvailability).map(([name, ok]) => (
                    <span
                      key={name}
                      className={`rounded px-1.5 py-0.5 font-medium ${
                        ok
                          ? 'bg-emerald-100 text-emerald-800 ring-1 ring-emerald-500/30 dark:bg-emerald-500/15 dark:text-emerald-300'
                          : 'bg-slate-200 text-slate-600 dark:bg-slate-800 dark:text-slate-400'
                      }`}
                    >
                      {name}: {ok ? 'ENV READY' : 'UI/unset'}
                    </span>
                  ))}
                </div>
                {probeResult && (
                  <div className="mt-2 space-y-1 border-t border-slate-200 pt-2 text-[11px] dark:border-slate-800">
                    {[
                      { label: 'LLM', res: probeResult.llm },
                      { label: 'Embed', res: probeResult.embedding },
                      { label: 'Store', res: probeResult.vectorStore },
                    ].map(({ label, res }) => (
                      <div key={label} className="flex items-start justify-between gap-2">
                        <span className="inline-flex items-center gap-1 font-medium text-slate-800 dark:text-slate-200">
                          {res.ok ? (
                            <CheckCircle2 className="h-3 w-3 text-emerald-500 dark:text-emerald-400" />
                          ) : (
                            <XCircle className="h-3 w-3 text-rose-500 dark:text-rose-400" />
                          )}
                          {label} ({res.provider})
                        </span>
                        <span className="text-right text-[10px] text-slate-500 dark:text-slate-400">
                          {res.latencyMs}ms · {res.detail}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* LLM Provider */}
              <section className="space-y-2 rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-950/60">
                <h4 className="font-semibold text-slate-800 dark:text-slate-200">1. LLM Provider</h4>
                <label className="block space-y-1">
                  <span className="text-[11px] text-slate-500 dark:text-slate-400">Provider</span>
                  <select
                    value={config.llm.provider}
                    onChange={(e) => {
                      const nextId = e.target.value as RuntimePipelineConfig['llm']['provider'];
                      const preset = catalog.llmProviders.find((p) => p.id === nextId);
                      onChangeConfig({
                        ...config,
                        llm: {
                          ...config.llm,
                          provider: nextId,
                          model: preset?.suggestedModels[0] ?? config.llm.model,
                          baseUrl: preset?.defaultBaseUrl,
                        },
                      });
                    }}
                    className={inputCls}
                  >
                    {catalog.llmProviders.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.label}
                      </option>
                    ))}
                  </select>
                </label>

                <div className="space-y-1">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] text-slate-500 dark:text-slate-400">
                      Model ID ({selectedLlmPreset?.suggestedModels.length ?? 0} available)
                    </span>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        disabled={fetchingLlmModels}
                        onClick={() => void handleFetchLiveLlmModels()}
                        className="text-[11px] font-medium text-indigo-600 hover:text-indigo-500 disabled:opacity-50 dark:text-indigo-400"
                      >
                        {fetchingLlmModels ? 'Fetching...' : 'Fetch Live'}
                      </button>
                      <button
                        type="button"
                        onClick={() => setCustomLlmModelMode((v) => !v)}
                        className="text-[11px] text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200"
                      >
                        {customLlmModelMode ? 'Use List' : 'Custom'}
                      </button>
                    </div>
                  </div>

                  {customLlmModelMode || !selectedLlmPreset?.suggestedModels.length ? (
                    <input
                      type="text"
                      value={config.llm.model}
                      placeholder="Enter any model ID..."
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          llm: { ...config.llm, model: e.target.value },
                        })
                      }
                      className={inputCls}
                    />
                  ) : (
                    <select
                      value={
                        selectedLlmPreset.suggestedModels.includes(config.llm.model)
                          ? config.llm.model
                          : '__custom__'
                      }
                      onChange={(e) => {
                        if (e.target.value === '__custom__') {
                          setCustomLlmModelMode(true);
                        } else {
                          onChangeConfig({
                            ...config,
                            llm: { ...config.llm, model: e.target.value },
                          });
                        }
                      }}
                      className={inputCls}
                    >
                      {selectedLlmPreset.suggestedModels.map((m) => (
                        <option key={m} value={m}>
                          {m}
                        </option>
                      ))}
                      {!selectedLlmPreset.suggestedModels.includes(config.llm.model) && (
                        <option value="__custom__">{config.llm.model} (custom)</option>
                      )}
                    </select>
                  )}

                  {liveModelNote && (
                    <p className="text-[10px] text-slate-500 dark:text-slate-400">{liveModelNote}</p>
                  )}
                </div>

                {selectedLlmPreset?.supportsCustomBaseUrl && (
                  <label className="block space-y-1">
                    <span className="text-[11px] text-slate-500 dark:text-slate-400">
                      Base URL (optional override)
                    </span>
                    <input
                      type="text"
                      value={config.llm.baseUrl ?? ''}
                      placeholder={selectedLlmPreset.defaultBaseUrl}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          llm: { ...config.llm, baseUrl: e.target.value || undefined },
                        })
                      }
                      className={inputCls}
                    />
                  </label>
                )}

                {selectedLlmPreset?.requiresApiKey && (
                  <label className="block space-y-1">
                    <span className="text-[11px] text-slate-500 dark:text-slate-400">
                      API Key (optional if set on server)
                    </span>
                    <input
                      type="password"
                      value={config.llm.apiKey ?? ''}
                      placeholder="Paste key for runtime override..."
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          llm: { ...config.llm, apiKey: e.target.value || undefined },
                        })
                      }
                      className={inputCls}
                    />
                  </label>
                )}

                <div className="grid grid-cols-2 gap-2 pt-1">
                  <label className="block space-y-1">
                    <span className="text-[11px] text-slate-500 dark:text-slate-400">
                      Temp ({config.llm.temperature})
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.1}
                      value={config.llm.temperature}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          llm: { ...config.llm, temperature: Number(e.target.value) },
                        })
                      }
                      className="w-full accent-indigo-600"
                    />
                  </label>
                  <label className="block space-y-1">
                    <span className="text-[11px] text-slate-500 dark:text-slate-400">
                      Max Tokens
                    </span>
                    <input
                      type="number"
                      min={128}
                      max={8192}
                      value={config.llm.maxTokens}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          llm: { ...config.llm, maxTokens: Number(e.target.value) || 1536 },
                        })
                      }
                      className={inputCls}
                    />
                  </label>
                </div>
              </section>

              {/* Embedding Provider */}
              <section className="space-y-2 rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-950/60">
                <h4 className="font-semibold text-slate-800 dark:text-slate-200">
                  2. Embedding Provider
                </h4>
                <select
                  value={config.embedding.provider}
                  onChange={(e) => {
                    const nextId = e.target
                      .value as RuntimePipelineConfig['embedding']['provider'];
                    const preset = catalog.embeddingProviders.find((p) => p.id === nextId);
                    onChangeConfig({
                      ...config,
                      embedding: {
                        ...config.embedding,
                        provider: nextId,
                        model: preset?.suggestedModels[0] ?? config.embedding.model,
                        baseUrl: preset?.defaultBaseUrl,
                      },
                    });
                  }}
                  className={inputCls}
                >
                  {catalog.embeddingProviders.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.label}
                    </option>
                  ))}
                </select>

                <div className="grid grid-cols-3 gap-2">
                  <label className="col-span-2 block space-y-1">
                    <span className="text-[11px] text-slate-500 dark:text-slate-400">Model</span>
                    <input
                      list="emb-models-datalist"
                      value={config.embedding.model}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          embedding: { ...config.embedding, model: e.target.value },
                        })
                      }
                      className={inputCls}
                    />
                    <datalist id="emb-models-datalist">
                      {selectedEmbPreset?.suggestedModels.map((m) => (
                        <option key={m} value={m} />
                      ))}
                    </datalist>
                  </label>
                  <label className="block space-y-1">
                    <span className="text-[11px] text-slate-500 dark:text-slate-400">Dims</span>
                    <input
                      type="number"
                      placeholder="auto"
                      value={config.embedding.dimensions ?? ''}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          embedding: {
                            ...config.embedding,
                            dimensions: e.target.value ? Number(e.target.value) : undefined,
                          },
                        })
                      }
                      className={inputCls}
                    />
                  </label>
                </div>

                {selectedEmbPreset?.requiresApiKey && (
                  <input
                    type="password"
                    value={config.embedding.apiKey ?? ''}
                    placeholder="Embedding API Key (optional if set in .env)"
                    onChange={(e) =>
                      onChangeConfig({
                        ...config,
                        embedding: { ...config.embedding, apiKey: e.target.value || undefined },
                      })
                    }
                    className={inputCls}
                  />
                )}

                <label className="flex items-center justify-between pt-1 text-[11px] text-slate-700 dark:text-slate-300">
                  <span>Auto-fallback to Local Sparse on error</span>
                  <input
                    type="checkbox"
                    checked={config.embedding.autoFallbackToLocal ?? true}
                    onChange={(e) =>
                      onChangeConfig({
                        ...config,
                        embedding: {
                          ...config.embedding,
                          autoFallbackToLocal: e.target.checked,
                        },
                      })
                    }
                    className="accent-indigo-600"
                  />
                </label>
              </section>

              {/* Vector Store */}
              <section className="space-y-2 rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-950/60">
                <div className="flex items-center justify-between">
                  <h4 className="font-semibold text-slate-800 dark:text-slate-200">
                    3. Vector Store
                  </h4>
                  <button
                    type="button"
                    onClick={async () => setStoreStatusMsg(await onCheckStoreStats())}
                    className="inline-flex items-center gap-1 text-[11px] font-medium text-indigo-600 hover:text-indigo-500 dark:text-indigo-400 dark:hover:text-indigo-300"
                  >
                    <Database className="h-3 w-3" /> Check Stats
                  </button>
                </div>
                <select
                  value={config.vectorStore.provider}
                  onChange={(e) =>
                    onChangeConfig({
                      ...config,
                      vectorStore: {
                        ...config.vectorStore,
                        provider: e.target
                          .value as RuntimePipelineConfig['vectorStore']['provider'],
                      },
                    })
                  }
                  className={inputCls}
                >
                  {catalog.vectorStores.map((vs) => (
                    <option key={vs.id} value={vs.id}>
                      {vs.label}
                    </option>
                  ))}
                </select>

                {config.vectorStore.provider === 'pinecone' && (
                  <div className="space-y-2 pt-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[11px] text-slate-500 dark:text-slate-400">
                        Pinecone Indexes ({pineconeIndexes.length})
                      </span>
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          disabled={loadingIndexes}
                          onClick={async () => {
                            setLoadingIndexes(true);
                            setStoreStatusMsg('');
                            try {
                              const found = await onFetchPineconeIndexes(
                                config.vectorStore.pineconeApiKey
                              );
                              setPineconeIndexes(found);
                              const compatible = found.find((i) => !i.hasSchema);
                              if (compatible) {
                                onChangeConfig({
                                  ...config,
                                  vectorStore: {
                                    ...config.vectorStore,
                                    pineconeIndexName: compatible.name,
                                    pineconeHost: compatible.host,
                                  },
                                  ...(compatible.dimension
                                    ? {
                                        embedding: {
                                          ...config.embedding,
                                          dimensions: compatible.dimension,
                                        },
                                      }
                                    : {}),
                                });
                                setStoreStatusMsg(
                                  `Found ${found.length} index(es). Selected "${compatible.name}" (${compatible.dimension ?? '?'}d).`
                                );
                              } else if (found.length > 0) {
                                setStoreStatusMsg(
                                  `Found ${found.length} Document-Schema index(es) which do not accept BYO vectors. Click "Create 768d Index" to create a Standard Vector Index.`
                                );
                              } else {
                                setStoreStatusMsg(
                                  'No indexes exist in your Pinecone account yet. Click "Create 768d Index" below.'
                                );
                              }
                            } catch (err) {
                              setStoreStatusMsg(
                                err instanceof Error ? err.message : 'Failed to fetch indexes'
                              );
                            } finally {
                              setLoadingIndexes(false);
                            }
                          }}
                          className="text-[11px] font-medium text-indigo-600 hover:text-indigo-500 disabled:opacity-50 dark:text-indigo-400"
                        >
                          {loadingIndexes ? 'Fetching...' : 'Fetch Indexes'}
                        </button>
                        <button
                          type="button"
                          disabled={creatingIndex}
                          onClick={async () => {
                            setCreatingIndex(true);
                            setStoreStatusMsg('');
                            try {
                              const currentName = config.vectorStore.pineconeIndexName?.trim();
                              const existingNames = new Set(pineconeIndexes.map((i) => i.name));
                              const targetName =
                                currentName && !existingNames.has(currentName)
                                  ? currentName
                                  : !existingNames.has('nexus-rag-768')
                                    ? 'nexus-rag-768'
                                    : `nexus-rag-${Date.now().toString(36).slice(-4)}`;
                              const targetDim = 768;
                              const created = await onCreatePineconeIndex(
                                targetName,
                                targetDim,
                                config.vectorStore.pineconeApiKey
                              );
                              setPineconeIndexes((prev) => [
                                created,
                                ...prev.filter((i) => i.name !== created.name),
                              ]);
                              const shouldUseGemini =
                                catalog.serverKeyAvailability.gemini ||
                                config.embedding.provider === 'gemini';
                              onChangeConfig({
                                ...config,
                                vectorStore: {
                                  ...config.vectorStore,
                                  pineconeIndexName: created.name,
                                  pineconeHost: created.host || undefined,
                                },
                                embedding: shouldUseGemini
                                  ? {
                                      ...config.embedding,
                                      provider: 'gemini',
                                      model: 'gemini-embedding-001',
                                      dimensions: created.dimension ?? targetDim,
                                    }
                                  : {
                                      ...config.embedding,
                                      provider: 'local-sparse',
                                      model: 'local-hash-tfidf-512',
                                      dimensions: created.dimension ?? targetDim,
                                    },
                              });
                              setStoreStatusMsg(
                                `Created standard vector index "${created.name}" (${created.dimension ?? targetDim}d) and synced embedding config.`
                              );
                            } catch (err) {
                              setStoreStatusMsg(
                                err instanceof Error ? err.message : 'Index creation failed'
                              );
                            } finally {
                              setCreatingIndex(false);
                            }
                          }}
                          className="text-[11px] font-medium text-emerald-600 hover:text-emerald-500 disabled:opacity-50 dark:text-emerald-400"
                        >
                          {creatingIndex ? 'Creating...' : 'Create 768d Index'}
                        </button>
                      </div>
                    </div>

                    {pineconeIndexes.length > 0 && (
                      <select
                        value={
                          pineconeIndexes.some(
                            (i) => i.name === config.vectorStore.pineconeIndexName
                          )
                            ? config.vectorStore.pineconeIndexName
                            : ''
                        }
                        onChange={(e) => {
                          const selected = pineconeIndexes.find((i) => i.name === e.target.value);
                          if (!selected) return;
                          onChangeConfig({
                            ...config,
                            vectorStore: {
                              ...config.vectorStore,
                              pineconeIndexName: selected.name,
                              pineconeHost: selected.host,
                            },
                            ...(selected.dimension
                              ? {
                                  embedding: {
                                    ...config.embedding,
                                    dimensions: selected.dimension,
                                  },
                                }
                              : {}),
                          });
                          setStoreStatusMsg(
                            selected.hasSchema
                              ? `"${selected.name}" uses a Document Schema and is incompatible with BYO vectors. Click "Create 768d Index" instead.`
                              : `Selected "${selected.name}" (${selected.dimension ?? '?'}d) and synced embedding Dims.`
                          );
                        }}
                        className={inputCls}
                      >
                        <option value="" disabled>
                          Select a Pinecone index...
                        </option>
                        {pineconeIndexes.map((idx) => (
                          <option key={idx.name} value={idx.name}>
                            {idx.hasSchema
                              ? `${idx.name} (document-schema — incompatible)`
                              : `${idx.name} (${idx.dimension ?? '?'}d · ${idx.metric ?? 'cosine'})`}
                          </option>
                        ))}
                      </select>
                    )}

                    <input
                      type="text"
                      value={config.vectorStore.pineconeIndexName ?? ''}
                      placeholder="Pinecone Index Name (e.g. nexus-rag)"
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          vectorStore: {
                            ...config.vectorStore,
                            pineconeIndexName: e.target.value || undefined,
                            pineconeHost: undefined,
                          },
                        })
                      }
                      className={inputCls}
                    />
                    <input
                      type="text"
                      value={config.vectorStore.pineconeHost ?? ''}
                      placeholder="Pinecone Host URL (optional, auto-resolved)"
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          vectorStore: {
                            ...config.vectorStore,
                            pineconeHost: e.target.value || undefined,
                          },
                        })
                      }
                      className={inputCls}
                    />
                    <input
                      type="password"
                      value={config.vectorStore.pineconeApiKey ?? ''}
                      placeholder="Pinecone API Key (optional if set in .env)"
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          vectorStore: {
                            ...config.vectorStore,
                            pineconeApiKey: e.target.value || undefined,
                          },
                        })
                      }
                      className={inputCls}
                    />
                  </div>
                )}

                {storeStatusMsg && (
                  <p className="rounded bg-slate-200/80 px-2 py-1 text-[11px] text-slate-800 dark:bg-slate-900 dark:text-slate-300">
                    {storeStatusMsg}
                  </p>
                )}
              </section>

              {/* Chunking, Retrieval & Guardrails */}
              <section className="space-y-2.5 rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-950/60">
                <h4 className="font-semibold text-slate-800 dark:text-slate-200">
                  4. Chunking, Retrieval & Guardrails
                </h4>
                <div className="grid grid-cols-2 gap-2">
                  <label className="block space-y-1">
                    <span className="text-[11px] text-slate-500 dark:text-slate-400">
                      Execution Mode
                    </span>
                    <select
                      value={config.retrieval.executionMode ?? 'agentic'}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          retrieval: {
                            ...config.retrieval,
                            executionMode: e.target
                              .value as RuntimePipelineConfig['retrieval']['executionMode'],
                          },
                        })
                      }
                      className={inputCls}
                    >
                      <option value="agentic">Agentic Tool-Use Loop</option>
                      <option value="fast">Fast Single-Pass RAG</option>
                    </select>
                  </label>
                  <label className="block space-y-1">
                    <span className="text-[11px] text-slate-500 dark:text-slate-400">
                      Max Agent Steps
                    </span>
                    <input
                      type="number"
                      min={1}
                      max={8}
                      value={config.retrieval.maxAgentSteps ?? 4}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          retrieval: {
                            ...config.retrieval,
                            maxAgentSteps: Math.max(1, Math.min(8, Number(e.target.value) || 4)),
                          },
                        })
                      }
                      className={inputCls}
                    />
                  </label>
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <label className="block space-y-1">
                    <span className="text-[11px] text-slate-500 dark:text-slate-400">
                      Chunk Strategy
                    </span>
                    <select
                      value={config.chunking.strategy}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          chunking: {
                            ...config.chunking,
                            strategy: e.target
                              .value as RuntimePipelineConfig['chunking']['strategy'],
                          },
                        })
                      }
                      className={inputCls}
                    >
                      {catalog.chunkingStrategies.map((c) => (
                        <option key={c.id} value={c.id}>
                          {c.label}
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="block space-y-1">
                    <span className="text-[11px] text-slate-500 dark:text-slate-400">
                      Retrieval Mode
                    </span>
                    <select
                      value={config.retrieval.mode}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          retrieval: {
                            ...config.retrieval,
                            mode: e.target.value as RuntimePipelineConfig['retrieval']['mode'],
                          },
                        })
                      }
                      className={inputCls}
                    >
                      {catalog.retrievalModes.map((r) => (
                        <option key={r.id} value={r.id}>
                          {r.label}
                        </option>
                      ))}
                    </select>
                  </label>
                </div>

                <div className="grid grid-cols-3 gap-2">
                  <label className="block space-y-1">
                    <span className="text-[11px] text-slate-500 dark:text-slate-400">
                      Chunk Size
                    </span>
                    <input
                      type="number"
                      min={200}
                      max={4000}
                      value={config.chunking.chunkSize}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          chunking: {
                            ...config.chunking,
                            chunkSize: Number(e.target.value) || 900,
                          },
                        })
                      }
                      className={inputCls}
                    />
                  </label>
                  <label className="block space-y-1">
                    <span className="text-[11px] text-slate-500 dark:text-slate-400">Overlap</span>
                    <input
                      type="number"
                      min={0}
                      max={1000}
                      value={config.chunking.chunkOverlap}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          chunking: {
                            ...config.chunking,
                            chunkOverlap: Number(e.target.value) || 150,
                          },
                        })
                      }
                      className={inputCls}
                    />
                  </label>
                  <label className="block space-y-1">
                    <span className="text-[11px] text-slate-500 dark:text-slate-400">Top-K</span>
                    <input
                      type="number"
                      min={1}
                      max={20}
                      value={config.retrieval.topK}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          retrieval: { ...config.retrieval, topK: Number(e.target.value) || 6 },
                        })
                      }
                      className={inputCls}
                    />
                  </label>
                </div>

                <div className="space-y-1.5 pt-1 text-[11px] text-slate-700 dark:text-slate-300">
                  <label className="flex items-center justify-between">
                    <span>Verifier Sub-Agent (grounding audit)</span>
                    <input
                      type="checkbox"
                      checked={config.retrieval.enableVerifierAgent ?? true}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          retrieval: {
                            ...config.retrieval,
                            enableVerifierAgent: e.target.checked,
                          },
                        })
                      }
                      className="accent-indigo-600"
                    />
                  </label>
                  <label className="flex items-center justify-between">
                    <span>Multi-step query decomposition</span>
                    <input
                      type="checkbox"
                      checked={config.retrieval.enableMultiStep}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          retrieval: { ...config.retrieval, enableMultiStep: e.target.checked },
                        })
                      }
                      className="accent-indigo-600"
                    />
                  </label>
                  <label className="flex items-center justify-between">
                    <span>Strict citation & abstention guardrail</span>
                    <input
                      type="checkbox"
                      checked={config.retrieval.strictGrounding}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          retrieval: { ...config.retrieval, strictGrounding: e.target.checked },
                        })
                      }
                      className="accent-indigo-600"
                    />
                  </label>
                  <label className="flex items-center justify-between">
                    <span>Prompt-injection guard</span>
                    <input
                      type="checkbox"
                      checked={config.retrieval.enableInjectionGuard}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          retrieval: {
                            ...config.retrieval,
                            enableInjectionGuard: e.target.checked,
                          },
                        })
                      }
                      className="accent-indigo-600"
                    />
                  </label>
                  <label className="flex items-center justify-between">
                    <span>Enable LRU response & embed cache</span>
                    <input
                      type="checkbox"
                      checked={config.cache.enabled && !config.cache.bypassCache}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          cache: {
                            ...config.cache,
                            enabled: e.target.checked,
                            bypassCache: !e.target.checked,
                          },
                        })
                      }
                      className="accent-indigo-600"
                    />
                  </label>
                </div>

                <button
                  type="button"
                  onClick={() => void onClearCache()}
                  className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white py-1.5 text-[11px] text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300 dark:hover:bg-slate-800"
                >
                  <Trash2 className="h-3 w-3" /> Clear In-Memory Cache
                </button>
              </section>
            </div>
          )}

          {tab === 'telemetry' && (
            <div className="space-y-4">
              <h4 className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Latest Query Observability
              </h4>
              {!telemetry ? (
                <div className="rounded-xl border border-dashed border-slate-300 p-4 text-center text-slate-500 dark:border-slate-800">
                  Ask a question in the chat to inspect retrieval timings, token usage, cost, and
                  agent execution steps.
                </div>
              ) : (
                <>
                  <div className="grid grid-cols-2 gap-2">
                  <label className="block space-y-1">
                    <span className="text-[11px] text-slate-500 dark:text-slate-400">
                      Execution Mode
                    </span>
                    <select
                      value={config.retrieval.executionMode ?? 'agentic'}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          retrieval: {
                            ...config.retrieval,
                            executionMode: e.target
                              .value as RuntimePipelineConfig['retrieval']['executionMode'],
                          },
                        })
                      }
                      className={inputCls}
                    >
                      <option value="agentic">Agentic Tool-Use Loop</option>
                      <option value="fast">Fast Single-Pass RAG</option>
                    </select>
                  </label>
                  <label className="block space-y-1">
                    <span className="text-[11px] text-slate-500 dark:text-slate-400">
                      Max Agent Steps
                    </span>
                    <input
                      type="number"
                      min={1}
                      max={8}
                      value={config.retrieval.maxAgentSteps ?? 4}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          retrieval: {
                            ...config.retrieval,
                            maxAgentSteps: Math.max(1, Math.min(8, Number(e.target.value) || 4)),
                          },
                        })
                      }
                      className={inputCls}
                    />
                  </label>
                </div>

                <div className="grid grid-cols-2 gap-2">
                    <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 dark:border-slate-800 dark:bg-slate-950/70">
                      <span className="text-[10px] text-slate-500 dark:text-slate-400">
                        Total Latency
                      </span>
                      <p className="text-base font-semibold text-slate-900 dark:text-white">
                        {telemetry.totalMs} ms
                      </p>
                    </div>
                    <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 dark:border-slate-800 dark:bg-slate-950/70">
                      <span className="text-[10px] text-slate-500 dark:text-slate-400">
                        Cache Status
                      </span>
                      <p className="text-base font-semibold text-emerald-600 dark:text-emerald-400">
                        {telemetry.cacheHit ? 'HIT' : 'MISS'}
                      </p>
                    </div>
                    <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 dark:border-slate-800 dark:bg-slate-950/70">
                      <span className="text-[10px] text-slate-500 dark:text-slate-400">
                        Retrieval / Embed
                      </span>
                      <p className="text-sm font-semibold text-slate-800 dark:text-slate-200">
                        {telemetry.retrievalMs}ms / {telemetry.embeddingMs}ms
                      </p>
                    </div>
                    <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 dark:border-slate-800 dark:bg-slate-950/70">
                      <span className="text-[10px] text-slate-500 dark:text-slate-400">
                        LLM Inference
                      </span>
                      <p className="text-sm font-semibold text-slate-800 dark:text-slate-200">
                        {telemetry.llmMs} ms
                      </p>
                    </div>
                    <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 dark:border-slate-800 dark:bg-slate-950/70">
                      <span className="text-[10px] text-slate-500 dark:text-slate-400">
                        Tokens (In / Out)
                      </span>
                      <p className="text-sm font-semibold text-slate-800 dark:text-slate-200">
                        {telemetry.promptTokens ?? '-'} / {telemetry.completionTokens ?? '-'}
                      </p>
                    </div>
                    <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 dark:border-slate-800 dark:bg-slate-950/70">
                      <span className="text-[10px] text-slate-500 dark:text-slate-400">
                        Est. Cost (USD)
                      </span>
                      <p className="text-sm font-semibold text-slate-800 dark:text-slate-200">
                        ${(telemetry.estimatedCostUsd ?? 0).toFixed(6)}
                      </p>
                    </div>
                  </div>

                  <div className="space-y-1.5 rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-950/70">
                    <div className="text-[11px] font-semibold text-slate-700 dark:text-slate-300">
                      Active Pipeline
                    </div>
                    <div className="text-[11px] text-slate-600 dark:text-slate-400">
                      LLM: {telemetry.llmProvider} / {telemetry.llmModel}
                    </div>
                    <div className="text-[11px] text-slate-600 dark:text-slate-400">
                      Embedder: {telemetry.embeddingProvider} / {telemetry.embeddingModel}
                    </div>
                    <div className="text-[11px] text-slate-600 dark:text-slate-400">
                      Store: {telemetry.vectorStore} · Mode: {telemetry.retrievalMode} (
                      {telemetry.retrievedCount} hits)
                    </div>
                    {telemetry.guardrailTriggered && (
                      <div className="mt-1 rounded bg-amber-100 px-2 py-1 text-[11px] text-amber-800 dark:bg-amber-500/15 dark:text-amber-300">
                        Guardrail: {telemetry.guardrailReason}
                      </div>
                    )}
                  </div>

                  <div className="space-y-2">
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                      Agent Execution Trace
                    </div>
                    {telemetry.steps.map((s, idx) => (
                      <div
                        key={`${s.step}-${idx}`}
                        className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 dark:border-slate-800 dark:bg-slate-950/70"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex items-center gap-1.5 min-w-0">
                            {s.kind && (
                              <span
                                className={`rounded px-1.5 py-0.5 text-[9px] font-semibold uppercase ${
                                  s.kind === 'tool_call'
                                    ? 'bg-emerald-100 text-emerald-800 dark:bg-emerald-500/20 dark:text-emerald-300'
                                    : s.kind === 'agent'
                                      ? 'bg-indigo-100 text-indigo-800 dark:bg-indigo-500/20 dark:text-indigo-300'
                                      : 'bg-slate-200 text-slate-700 dark:bg-slate-800 dark:text-slate-300'
                                }`}
                              >
                                {s.kind.replace('_', ' ')}
                              </span>
                            )}
                            <span className="truncate font-mono text-[11px] font-semibold text-indigo-600 dark:text-indigo-300">
                              {s.step}
                            </span>
                          </div>
                          <span className="shrink-0 text-[10px] text-slate-500 dark:text-slate-400">
                            {s.durationMs} ms
                          </span>
                        </div>
                        {s.toolArgs && Object.keys(s.toolArgs).length > 0 && (
                          <pre className="mt-1 overflow-x-auto rounded bg-slate-100 px-2 py-1 font-mono text-[10px] text-slate-700 dark:bg-slate-900 dark:text-slate-300">
                            {JSON.stringify(s.toolArgs)}
                          </pre>
                        )}
                        <p className="mt-1 text-[11px] text-slate-600 dark:text-slate-400">
                          {s.detail}
                        </p>
                      </div>
                    ))}
                  </div>
                </>
              )}
            </div>
          )}

          {tab === 'eval' && (
            <div className="space-y-4">
              <div>
                <h4 className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  Hands-On RAG Eval Harness
                </h4>
                <p className="mt-1 text-[11px] text-slate-600 dark:text-slate-400">
                  Runs uncached queries against the active workspace and scores keyword recall,
                  citations, and abstention accuracy.
                </p>
              </div>

              {samples.length > 0 && (
                <div className="space-y-1">
                  <span className="text-[11px] text-slate-500 dark:text-slate-400">
                    Load Sample Eval Preset
                  </span>
                  <select
                    defaultValue=""
                    onChange={(e) => {
                      const found = samples.find((s) => s.id === e.target.value);
                      if (found) {
                        setEvalJson(JSON.stringify(found.sampleEvalCases, null, 2));
                      }
                    }}
                    className={inputCls}
                  >
                    <option value="" disabled>
                      Choose sample dataset eval cases...
                    </option>
                    {samples.map((s) => (
                      <option key={s.id} value={s.id}>
                        {s.title} ({s.sampleEvalCases.length} cases)
                      </option>
                    ))}
                  </select>
                </div>
              )}

              <textarea
                rows={9}
                value={evalJson}
                onChange={(e) => setEvalJson(e.target.value)}
                className="w-full rounded-lg border border-slate-300 bg-white p-2.5 font-mono text-[11px] text-slate-800 focus:border-indigo-500 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
              />

              <button
                type="button"
                disabled={runningEval}
                onClick={() => void handleEval()}
                className="w-full rounded-lg bg-indigo-600 py-2 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
              >
                {runningEval ? 'Running Eval Suite...' : 'Run Eval Suite'}
              </button>

              {evalError && (
                <div className="rounded-lg border border-rose-500/40 bg-rose-50 p-2.5 text-[11px] text-rose-700 dark:bg-rose-500/10 dark:text-rose-300">
                  {evalError}
                </div>
              )}

              {evalSummary && (
                <div className="space-y-3">
                  <div className="grid grid-cols-2 gap-2">
                  <label className="block space-y-1">
                    <span className="text-[11px] text-slate-500 dark:text-slate-400">
                      Execution Mode
                    </span>
                    <select
                      value={config.retrieval.executionMode ?? 'agentic'}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          retrieval: {
                            ...config.retrieval,
                            executionMode: e.target
                              .value as RuntimePipelineConfig['retrieval']['executionMode'],
                          },
                        })
                      }
                      className={inputCls}
                    >
                      <option value="agentic">Agentic Tool-Use Loop</option>
                      <option value="fast">Fast Single-Pass RAG</option>
                    </select>
                  </label>
                  <label className="block space-y-1">
                    <span className="text-[11px] text-slate-500 dark:text-slate-400">
                      Max Agent Steps
                    </span>
                    <input
                      type="number"
                      min={1}
                      max={8}
                      value={config.retrieval.maxAgentSteps ?? 4}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          retrieval: {
                            ...config.retrieval,
                            maxAgentSteps: Math.max(1, Math.min(8, Number(e.target.value) || 4)),
                          },
                        })
                      }
                      className={inputCls}
                    />
                  </label>
                </div>

                <div className="grid grid-cols-2 gap-2">
                    <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 dark:border-slate-800 dark:bg-slate-950/70">
                      <span className="text-[10px] text-slate-500 dark:text-slate-400">
                        Pass Rate
                      </span>
                      <p className="text-base font-semibold text-slate-900 dark:text-white">
                        {Math.round(evalSummary.passRate * 100)}% ({evalSummary.passedCases}/
                        {evalSummary.totalCases})
                      </p>
                    </div>
                    <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 dark:border-slate-800 dark:bg-slate-950/70">
                      <span className="text-[10px] text-slate-500 dark:text-slate-400">
                        Citation Rate
                      </span>
                      <p className="text-base font-semibold text-indigo-600 dark:text-indigo-300">
                        {Math.round(evalSummary.citationRate * 100)}%
                      </p>
                    </div>
                  </div>

                  <div className="space-y-2">
                    {evalSummary.results.map((r) => (
                      <div
                        key={r.id}
                        className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 dark:border-slate-800 dark:bg-slate-950/70"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="inline-flex items-center gap-1 font-medium text-slate-800 dark:text-slate-200">
                            {r.passed ? (
                              <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500 dark:text-emerald-400" />
                            ) : (
                              <XCircle className="h-3.5 w-3.5 text-rose-500 dark:text-rose-400" />
                            )}
                            {r.id}
                          </span>
                          <span className="text-[10px] text-slate-500 dark:text-slate-400">
                            {r.latencyMs}ms
                          </span>
                        </div>
                        <p className="mt-1 text-[11px] text-slate-600 dark:text-slate-400">
                          {r.reason}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </aside>
    </>
  );
};
