import React, { useCallback, useEffect, useRef, useState } from 'react';
import type {
  DocumentRecord,
  DomainProfile,
  EvalCase,
  RuntimePipelineConfig,
  TelemetryTrace,
  Workspace,
} from '@nexus-rag/shared';
import {
  apiClient,
  type CatalogResponse,
  type ProviderProbeResult,
  type SampleDatasetSummary,
} from './api/client';
import { ChatPane, type UiChatTurn } from './components/ChatPane';
import { EngineDrawer } from './components/EngineDrawer';
import { LoginGate } from './components/LoginGate';
import { Sidebar } from './components/Sidebar';

const CONFIG_STORAGE_KEY = 'nexus-rag:runtime-config:v2';
const TURNS_STORAGE_KEY = 'nexus-rag:chat-turns:v1';
const THEME_STORAGE_KEY = 'nexus-rag:theme:v1';
const WORKSPACES_STORAGE_KEY = 'nexus-rag:workspaces:v1';
const ACTIVE_WS_STORAGE_KEY = 'nexus-rag:active-workspace:v1';

export const App: React.FC = () => {
  const [catalog, setCatalog] = useState<CatalogResponse | null>(null);
  const [config, setConfig] = useState<RuntimePipelineConfig | null>(null);
  const [profiles, setProfiles] = useState<DomainProfile[]>([]);
  const [samples, setSamples] = useState<SampleDatasetSummary[]>([]);
  const [workspaces, setWorkspaces] = useState<Workspace[]>([]);
  const [activeWorkspaceId, setActiveWorkspaceId] = useState<string>('default');
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [turnsByWorkspace, setTurnsByWorkspace] = useState<Record<string, UiChatTurn[]>>(() => {
    try {
      const savedTurns = localStorage.getItem(TURNS_STORAGE_KEY);
      return savedTurns ? (JSON.parse(savedTurns) as Record<string, UiChatTurn[]>) : {};
    } catch {
      return {};
    }
  });
  const [latestTelemetry, setLatestTelemetry] = useState<TelemetryTrace | undefined>();
  const [sidebarMobileOpen, setSidebarMobileOpen] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(() =>
    typeof window !== 'undefined' ? window.innerWidth >= 1024 : true
  );
  const [theme, setTheme] = useState<'dark' | 'light'>(() => {
    try {
      const saved = localStorage.getItem(THEME_STORAGE_KEY);
      return saved === 'light' ? 'light' : 'dark';
    } catch {
      return 'dark';
    }
  });
  const [isUploading, setIsUploading] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [bannerError, setBannerError] = useState<string | null>(null);
  const [bannerNotice, setBannerNotice] = useState<string | null>(null);
  const [probeResult, setProbeResult] = useState<ProviderProbeResult | null>(null);
  const [probing, setProbing] = useState(false);
  const probeSeqRef = useRef(0);
  const [authState, setAuthState] = useState<{
    checked: boolean;
    enabled: boolean;
    authenticated: boolean;
  }>({ checked: false, enabled: false, authenticated: false });

  const runProbe = useCallback(async (wsId: string, cfg: RuntimePipelineConfig) => {
    const seq = ++probeSeqRef.current;
    setProbing(true);
    try {
      const res = await apiClient.probeProviders(wsId, cfg);
      if (probeSeqRef.current === seq) {
        setProbeResult(res);
      }
      return res;
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Probe request failed';
      const fallback: ProviderProbeResult = {
        llm: { ok: false, provider: cfg.llm.provider, latencyMs: 0, detail: msg },
        embedding: { ok: false, provider: cfg.embedding.provider, latencyMs: 0, detail: msg },
        vectorStore: { ok: false, provider: cfg.vectorStore.provider, latencyMs: 0, detail: msg },
      };
      if (probeSeqRef.current === seq) {
        setProbeResult(fallback);
      }
      return fallback;
    } finally {
      if (probeSeqRef.current === seq) {
        setProbing(false);
      }
    }
  }, []);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'dark') root.classList.add('dark');
    else root.classList.remove('dark');
    try {
      localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Ignore storage quota issues
    }
  }, [theme]);

  const loadWorkspaceDocs = useCallback(async (wsId: string) => {
    const res = await apiClient.listDocuments(wsId);
    setDocuments(res.documents);
  }, []);

  const refreshWorkspaces = useCallback(async () => {
    const res = await apiClient.listWorkspaces();
    setWorkspaces(res.workspaces);
  }, []);

  const bootstrap = useCallback(async () => {
    try {
      const auth = await apiClient.getAuthStatus();
      setAuthState({ checked: true, enabled: auth.enabled, authenticated: auth.authenticated });
      if (auth.enabled && !auth.authenticated) {
        return;
      }
      const [cat, profRes, wsRes, sampleRes] = await Promise.all([
          apiClient.getCatalog(),
          apiClient.listProfiles(),
          apiClient.listWorkspaces(),
          apiClient.listSamples(),
        ]);
        setCatalog(cat);
        setProfiles(profRes.profiles);
        setSamples(sampleRes.samples);

        let initialConfig = cat.defaultConfig;
        const saved = localStorage.getItem(CONFIG_STORAGE_KEY);
        if (saved) {
          try {
            const parsed = JSON.parse(saved) as Partial<RuntimePipelineConfig>;
            const savedEmbProvider = parsed.embedding?.provider;
            const staleOpenAiEmb =
              savedEmbProvider === 'openai-compat' &&
              !parsed.embedding?.apiKey?.trim() &&
              !cat.serverKeyAvailability.openai;

            const rawEmbModel = parsed.embedding?.model;
            const migratedEmbModel =
              rawEmbModel === 'text-embedding-004'
                ? cat.defaultConfig.embedding.model
                : rawEmbModel;

            const savedLlmProvider = parsed.llm?.provider ?? cat.defaultConfig.llm.provider;
            const providerLiveModels =
              cat.llmProviders.find((p) => p.id === savedLlmProvider)?.suggestedModels ?? [];
            let migratedLlmModel = parsed.llm?.model ?? cat.defaultConfig.llm.model;
            if (
              migratedLlmModel === 'gemini-2.5-flash' ||
              migratedLlmModel === 'gemini-2.0-flash'
            ) {
              migratedLlmModel = 'gemini-3.5-flash-lite';
            } else if (
              providerLiveModels.length > 0 &&
              !providerLiveModels.includes(migratedLlmModel) &&
              migratedLlmModel === 'llama-3.3-70b-versatile'
            ) {
              migratedLlmModel = providerLiveModels[0]!;
            }

            initialConfig = {
              llm: {
                ...cat.defaultConfig.llm,
                ...parsed.llm,
                model: migratedLlmModel,
              },
              embedding: staleOpenAiEmb
                ? cat.defaultConfig.embedding
                : {
                    ...cat.defaultConfig.embedding,
                    ...parsed.embedding,
                    ...(migratedEmbModel ? { model: migratedEmbModel } : {}),
                  },
              vectorStore: { ...cat.defaultConfig.vectorStore, ...parsed.vectorStore },
              cache: { ...cat.defaultConfig.cache, ...parsed.cache },
              chunking: { ...cat.defaultConfig.chunking, ...parsed.chunking },
              retrieval: { ...cat.defaultConfig.retrieval, ...parsed.retrieval },
            };
            localStorage.setItem(CONFIG_STORAGE_KEY, JSON.stringify(initialConfig));
          } catch {
            initialConfig = cat.defaultConfig;
          }
        }
        setConfig(initialConfig);

        let savedWorkspaces: Array<{ id: string; name: string; profileId: string }> = [];
        let preferredWsId = 'default';
        try {
          const rawWs = localStorage.getItem(WORKSPACES_STORAGE_KEY);
          if (rawWs) {
            const parsedWs = JSON.parse(rawWs) as Array<{ id: string; name: string; profileId: string }>;
            if (Array.isArray(parsedWs)) savedWorkspaces = parsedWs;
          }
          preferredWsId = localStorage.getItem(ACTIVE_WS_STORAGE_KEY) || 'default';
        } catch {
          // Ignore malformed localStorage workspace snapshot
        }

        let finalWorkspaces = wsRes.workspaces;
        if (
          initialConfig.vectorStore.provider === 'pinecone' ||
          cat.serverKeyAvailability.pinecone ||
          savedWorkspaces.length > 0
        ) {
          try {
            const syncRes = await apiClient.syncWorkspaces({
              knownWorkspaces: savedWorkspaces.map((w) => ({
                id: w.id,
                name: w.name,
                profileId: w.profileId || 'general-docs',
              })),
              activeWorkspaceId: preferredWsId,
              config: initialConfig,
            });
            finalWorkspaces = syncRes.workspaces;
            if (syncRes.recoveredDocuments > 0) {
              setBannerNotice(
                `Restored ${syncRes.recoveredDocuments} cloud document(s) from Pinecone.`
              );
            }
          } catch {
            // Keep initial server workspace list if sync fails
          }
        }

        setWorkspaces(finalWorkspaces);
        const firstWs =
          finalWorkspaces.find((w) => w.id === preferredWsId)?.id ??
          finalWorkspaces[0]?.id ??
          'default';
        setActiveWorkspaceId(firstWs);
        await loadWorkspaceDocs(firstWs);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : 'Failed to load workbench');
    }
  }, [loadWorkspaceDocs]);

  useEffect(() => {
    void bootstrap();
  }, [bootstrap]);

  const handlePasscodeLogin = async (passcode: string) => {
    await apiClient.loginWithPasscode(passcode);
    await bootstrap();
  };

  const handleLogout = async () => {
    await apiClient.logout().catch(() => undefined);
    setCatalog(null);
    setConfig(null);
    setAuthState({ checked: true, enabled: true, authenticated: false });
  };

  const handleUpdateConfig = (next: RuntimePipelineConfig) => {
    setConfig(next);
    try {
      localStorage.setItem(CONFIG_STORAGE_KEY, JSON.stringify(next));
    } catch {
      // Ignore storage quota issues
    }
  };

  useEffect(() => {
    try {
      localStorage.setItem(TURNS_STORAGE_KEY, JSON.stringify(turnsByWorkspace));
    } catch {
      // Ignore storage quota issues
    }
  }, [turnsByWorkspace]);

  useEffect(() => {
    if (workspaces.length === 0) return;
    try {
      localStorage.setItem(
        WORKSPACES_STORAGE_KEY,
        JSON.stringify(workspaces.map((w) => ({ id: w.id, name: w.name, profileId: w.profileId })))
      );
      localStorage.setItem(ACTIVE_WS_STORAGE_KEY, activeWorkspaceId);
    } catch {
      // Ignore storage quota issues
    }
  }, [workspaces, activeWorkspaceId]);

  useEffect(() => {
    if (!config) return;
    const timer = window.setTimeout(() => {
      void runProbe(activeWorkspaceId, config);
    }, 350);
    return () => window.clearTimeout(timer);
  }, [
    activeWorkspaceId,
    config?.llm.provider,
    config?.llm.model,
    config?.llm.apiKey,
    config?.llm.baseUrl,
    config?.embedding.provider,
    config?.embedding.model,
    config?.embedding.apiKey,
    config?.embedding.baseUrl,
    config?.vectorStore.provider,
    config?.vectorStore.pineconeIndexName,
    config?.vectorStore.pineconeHost,
    config?.vectorStore.pineconeApiKey,
    runProbe,
  ]);

  const activeWorkspace = workspaces.find((w) => w.id === activeWorkspaceId);
  const activeProfileId = activeWorkspace?.profileId ?? 'general-docs';
  const activeProfile = profiles.find((p) => p.id === activeProfileId);

  const handleSelectWorkspace = async (id: string) => {
    setActiveWorkspaceId(id);
    await loadWorkspaceDocs(id);
  };

  const handleCreateWorkspace = async (name: string, profileId: string) => {
    const res = await apiClient.createWorkspace(name, profileId);
    await refreshWorkspaces();
    setActiveWorkspaceId(res.workspace.id);
    await loadWorkspaceDocs(res.workspace.id);
  };

  const handleDeleteWorkspace = async (id: string) => {
    await apiClient.deleteWorkspace(id);
    await refreshWorkspaces();
    if (activeWorkspaceId === id) {
      setActiveWorkspaceId('default');
      await loadWorkspaceDocs('default');
    }
  };

  const handleChangeProfile = async (profileId: string) => {
    await apiClient.updateWorkspace(activeWorkspaceId, { profileId });
    await refreshWorkspaces();
    const prof = profiles.find((p) => p.id === profileId);
    if (prof && config) {
      handleUpdateConfig({
        ...config,
        chunking: { ...config.chunking, strategy: prof.defaultChunkingStrategy },
        retrieval: { ...config.retrieval, mode: prof.defaultRetrievalMode },
      });
    }
  };

  const handleCreateProfile = async (profile: DomainProfile) => {
    const res = await apiClient.createProfile(profile);
    const profList = await apiClient.listProfiles();
    setProfiles(profList.profiles);
    await handleChangeProfile(res.profile.id);
  };

  const handleUploadFiles = async (files: FileList) => {
    if (!config) return;
    setBannerError(null);
    setIsUploading(true);
    try {
      for (const file of Array.from(files)) {
        await apiClient.ingestFile(activeWorkspaceId, file, config);
      }
      await Promise.all([loadWorkspaceDocs(activeWorkspaceId), refreshWorkspaces()]);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : 'File ingestion failed');
    } finally {
      setIsUploading(false);
    }
  };

  const handleIngestText = async (filename: string, content: string) => {
    if (!config) return;
    setBannerError(null);
    setIsUploading(true);
    try {
      await apiClient.ingestText(activeWorkspaceId, filename, content, config);
      await Promise.all([loadWorkspaceDocs(activeWorkspaceId), refreshWorkspaces()]);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : 'Text ingestion failed');
    } finally {
      setIsUploading(false);
    }
  };

  const handleDeleteDocument = async (docId: string) => {
    await apiClient.deleteDocument(
      activeWorkspaceId,
      docId,
      config?.vectorStore.pineconeIndexName
    );
    await Promise.all([loadWorkspaceDocs(activeWorkspaceId), refreshWorkspaces()]);
  };

  const handleSeedSample = async (sampleId: string) => {
    if (!config) return;
    setBannerError(null);
    setBannerNotice(null);
    setIsUploading(true);
    try {
      const res = await apiClient.seedSample(activeWorkspaceId, sampleId, config);
      await Promise.all([loadWorkspaceDocs(activeWorkspaceId), refreshWorkspaces()]);
      if (res.embeddingFallbackReason) {
        setBannerNotice(
          `Seeded sample with Local Sparse fallback (${res.embeddingFallbackReason})`
        );
      }
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : 'Sample seeding failed');
    } finally {
      setIsUploading(false);
    }
  };

  const handleClearChat = () => {
    setTurnsByWorkspace((prev) => ({
      ...prev,
      [activeWorkspaceId]: [],
    }));
    setLatestTelemetry(undefined);
  };

  const handleExportMarkdown = () => {
    const turns = turnsByWorkspace[activeWorkspaceId] ?? [];
    if (turns.length === 0) return;
    const lines: string[] = [
      `# Nexus RAG Session Export — ${activeWorkspace?.name ?? activeWorkspaceId}`,
      `Profile: ${activeProfile?.name ?? activeProfileId}`,
      `Exported: ${new Date().toISOString()}`,
      '',
    ];
    for (const t of turns) {
      lines.push(`## ${t.role === 'user' ? 'Question' : 'Answer'}`);
      lines.push(t.content || t.error || '');
      if (t.citations && t.citations.length > 0) {
        lines.push('', '### Grounded Sources');
        for (const c of t.citations) {
          lines.push(`- **[${c.ref}] ${c.filename} (chunk #${c.chunkIndex}, score ${c.score})**: ${c.excerpt.replace(/\n+/g, ' ').slice(0, 220)}...`);
        }
      }
      if (t.telemetry) {
        lines.push(
          '',
          `_Telemetry: ${t.telemetry.totalMs}ms | LLM=${t.telemetry.llmProvider}/${t.telemetry.llmModel} | Embed=${t.telemetry.embeddingProvider} | Store=${t.telemetry.vectorStore} | Cache=${t.telemetry.cacheHit ? 'HIT' : 'MISS'}_`
        );
      }
      lines.push('');
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `nexus-rag-${activeWorkspaceId}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleSendQuestion = async (question: string) => {
    if (!config) return;
    setBannerError(null);
    const existingTurns = turnsByWorkspace[activeWorkspaceId] ?? [];
    const userTurn: UiChatTurn = {
      id: `u-${Date.now()}`,
      role: 'user',
      content: question,
    };
    const assistantId = `a-${Date.now()}`;
    const assistantTurn: UiChatTurn = {
      id: assistantId,
      role: 'assistant',
      content: '',
    };

    setTurnsByWorkspace((prev) => ({
      ...prev,
      [activeWorkspaceId]: [...existingTurns, userTurn, assistantTurn],
    }));
    setIsStreaming(true);

    try {
      const history = existingTurns
        .filter((t) => !t.error && t.content.trim())
        .slice(-6)
        .map((t) => ({ role: t.role, content: t.content }));

      const finalResponse = await apiClient.streamQuery(
        {
          workspaceId: activeWorkspaceId,
          question,
          profileId: activeProfileId,
          history,
          config,
        },
        (token) => {
          setTurnsByWorkspace((prev) => ({
            ...prev,
            [activeWorkspaceId]: (prev[activeWorkspaceId] ?? []).map((t) =>
              t.id === assistantId ? { ...t, content: t.content + token } : t
            ),
          }));
        }
      );

      setLatestTelemetry(finalResponse.telemetry);
      setTurnsByWorkspace((prev) => ({
        ...prev,
        [activeWorkspaceId]: (prev[activeWorkspaceId] ?? []).map((t) =>
          t.id === assistantId
            ? {
                ...t,
                content: finalResponse.answer,
                citations: finalResponse.citations,
                telemetry: finalResponse.telemetry,
              }
            : t
        ),
      }));
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Query failed';
      setTurnsByWorkspace((prev) => ({
        ...prev,
        [activeWorkspaceId]: (prev[activeWorkspaceId] ?? []).map((t) =>
          t.id === assistantId ? { ...t, error: msg } : t
        ),
      }));
    } finally {
      setIsStreaming(false);
    }
  };

  if (!authState.checked) {
    return (
      <div className="flex h-[100dvh] items-center justify-center bg-slate-50 text-sm text-slate-600 dark:bg-slate-950 dark:text-slate-400">
        Checking session...
      </div>
    );
  }

  if (authState.enabled && !authState.authenticated) {
    return <LoginGate onSubmitPasscode={handlePasscodeLogin} />;
  }

  if (!catalog || !config) {
    return (
      <div className="flex h-[100dvh] items-center justify-center bg-slate-50 text-sm text-slate-600 dark:bg-slate-950 dark:text-slate-400">
        {bannerError ? `Error: ${bannerError}` : 'Loading Nexus RAG Workbench...'}
      </div>
    );
  }

  return (
    <div className="flex h-[100dvh] w-screen flex-col overflow-hidden bg-slate-50 dark:bg-slate-950">
      {bannerError && (
        <div className="flex items-center justify-between border-b border-rose-300 bg-rose-50 px-4 py-2 text-xs text-rose-800 dark:border-rose-800 dark:bg-rose-950/90 dark:text-rose-200">
          <span>{bannerError}</span>
          <button
            type="button"
            onClick={() => setBannerError(null)}
            className="rounded px-2 py-0.5 hover:bg-rose-200/70 dark:hover:bg-rose-900"
          >
            Dismiss
          </button>
        </div>
      )}

      {bannerNotice && (
        <div className="flex items-center justify-between border-b border-amber-300 bg-amber-50 px-4 py-2 text-xs text-amber-900 dark:border-amber-800/80 dark:bg-amber-950/70 dark:text-amber-200">
          <span>{bannerNotice}</span>
          <button
            type="button"
            onClick={() => setBannerNotice(null)}
            className="rounded px-2 py-0.5 hover:bg-amber-200/70 dark:hover:bg-amber-900"
          >
            Dismiss
          </button>
        </div>
      )}

      <div className="relative flex min-h-0 flex-1 overflow-hidden">
        <Sidebar
          workspaces={workspaces}
          activeWorkspaceId={activeWorkspaceId}
          profiles={profiles}
          activeProfileId={activeProfileId}
          documents={documents}
          isUploading={isUploading}
          mobileOpen={sidebarMobileOpen}
          onCloseMobile={() => setSidebarMobileOpen(false)}
          onSelectWorkspace={(id) => void handleSelectWorkspace(id)}
          onCreateWorkspace={handleCreateWorkspace}
          onDeleteWorkspace={handleDeleteWorkspace}
          onChangeProfile={(id) => void handleChangeProfile(id)}
          onCreateProfile={handleCreateProfile}
          onUploadFiles={handleUploadFiles}
          onIngestText={handleIngestText}
          onDeleteDocument={handleDeleteDocument}
        />

        <ChatPane
          workspaceName={activeWorkspace?.name ?? 'Default Workspace'}
          activeProfile={activeProfile}
          config={config}
          turns={turnsByWorkspace[activeWorkspaceId] ?? []}
          samples={samples}
          hasDocuments={documents.length > 0}
          isUploading={isUploading}
          isStreaming={isStreaming}
          drawerOpen={drawerOpen}
          theme={theme}
          probeResult={probeResult}
          probing={probing}
          authEnabled={authState.enabled}
          onLogout={handleLogout}
          onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
          onOpenSidebarMobile={() => setSidebarMobileOpen(true)}
          onToggleDrawer={() => setDrawerOpen((v) => !v)}
          onOpenEngine={() => setDrawerOpen(true)}
          onSendQuestion={handleSendQuestion}
          onSeedSample={handleSeedSample}
          onClearChat={handleClearChat}
          onExportMarkdown={handleExportMarkdown}
          onSelectTelemetry={(t) => {
            setLatestTelemetry(t);
            setDrawerOpen(true);
          }}
        />

        {drawerOpen && (
          <EngineDrawer
            catalog={catalog}
            config={config}
            telemetry={latestTelemetry}
            samples={samples}
            workspaceId={activeWorkspaceId}
            probeResult={probeResult}
            probing={probing}
            onCloseMobile={() => setDrawerOpen(false)}
            onChangeConfig={handleUpdateConfig}
            onResetConfig={() => handleUpdateConfig(catalog.defaultConfig)}
            onClearCache={async () => {
              await apiClient.clearCache();
            }}
            onCheckStoreStats={async () => {
              try {
                const res = await apiClient.getVectorStats(activeWorkspaceId, config);
                return `${res.stats.provider}: ${res.stats.totalVectors} vectors (${res.stats.details ?? 'ok'})`;
              } catch (err) {
                return err instanceof Error ? err.message : 'Stats check failed';
              }
            }}
            onProbeProviders={() => runProbe(activeWorkspaceId, config)}
            onDiscoverModels={async (kind, provider, apiKey, baseUrl) => {
              const res = await apiClient.discoverModels(kind, provider, apiKey, baseUrl);
              if (res.models.length > 0 && kind === 'llm') {
                setCatalog((prev) =>
                  prev
                    ? {
                        ...prev,
                        llmProviders: prev.llmProviders.map((p) =>
                          p.id === provider ? { ...p, suggestedModels: res.models } : p
                        ),
                      }
                    : prev
                );
              }
              return res.models;
            }}
            onFetchPineconeIndexes={async (apiKey) => {
              const res = await apiClient.listPineconeIndexes(apiKey);
              return res.indexes;
            }}
            onCreatePineconeIndex={async (name, dimension, apiKey) => {
              const res = await apiClient.createPineconeIndex(name, dimension, apiKey);
              return res.index;
            }}
            onRunEval={(cases: EvalCase[]) =>
              apiClient.runEval(activeWorkspaceId, activeProfileId, cases, config)
            }
          />
        )}
      </div>
    </div>
  );
};

export default App;
