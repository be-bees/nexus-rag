import React, { useCallback, useEffect, useState } from 'react';
import type {
  DocumentRecord,
  DomainProfile,
  EvalCase,
  RuntimePipelineConfig,
  TelemetryTrace,
  Workspace,
} from '@nexus-rag/shared';
import { apiClient, type CatalogResponse } from './api/client';
import { ChatPane, type UiChatTurn } from './components/ChatPane';
import { EngineDrawer } from './components/EngineDrawer';
import { Sidebar } from './components/Sidebar';

const CONFIG_STORAGE_KEY = 'nexus-rag:runtime-config:v1';

export const App: React.FC = () => {
  const [catalog, setCatalog] = useState<CatalogResponse | null>(null);
  const [config, setConfig] = useState<RuntimePipelineConfig | null>(null);
  const [profiles, setProfiles] = useState<DomainProfile[]>([]);
  const [workspaces, setWorkspaces] = useState<Workspace[]>([]);
  const [activeWorkspaceId, setActiveWorkspaceId] = useState<string>('default');
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [turnsByWorkspace, setTurnsByWorkspace] = useState<Record<string, UiChatTurn[]>>({});
  const [latestTelemetry, setLatestTelemetry] = useState<TelemetryTrace | undefined>();
  const [drawerOpen, setDrawerOpen] = useState(true);
  const [isUploading, setIsUploading] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [bannerError, setBannerError] = useState<string | null>(null);

  const loadWorkspaceDocs = useCallback(async (wsId: string) => {
    const res = await apiClient.listDocuments(wsId);
    setDocuments(res.documents);
  }, []);

  const refreshWorkspaces = useCallback(async () => {
    const res = await apiClient.listWorkspaces();
    setWorkspaces(res.workspaces);
  }, []);

  useEffect(() => {
    async function bootstrap() {
      try {
        const [cat, profRes, wsRes] = await Promise.all([
          apiClient.getCatalog(),
          apiClient.listProfiles(),
          apiClient.listWorkspaces(),
        ]);
        setCatalog(cat);
        setProfiles(profRes.profiles);
        setWorkspaces(wsRes.workspaces);

        const saved = localStorage.getItem(CONFIG_STORAGE_KEY);
        if (saved) {
          try {
            const parsed = JSON.parse(saved) as Partial<RuntimePipelineConfig>;
            setConfig({
              llm: { ...cat.defaultConfig.llm, ...parsed.llm },
              embedding: { ...cat.defaultConfig.embedding, ...parsed.embedding },
              vectorStore: { ...cat.defaultConfig.vectorStore, ...parsed.vectorStore },
              cache: { ...cat.defaultConfig.cache, ...parsed.cache },
              chunking: { ...cat.defaultConfig.chunking, ...parsed.chunking },
              retrieval: { ...cat.defaultConfig.retrieval, ...parsed.retrieval },
            });
          } catch {
            setConfig(cat.defaultConfig);
          }
        } else {
          setConfig(cat.defaultConfig);
        }

        const firstWs = wsRes.workspaces[0]?.id ?? 'default';
        setActiveWorkspaceId(firstWs);
        await loadWorkspaceDocs(firstWs);
      } catch (err) {
        setBannerError(err instanceof Error ? err.message : 'Failed to load workbench');
      }
    }
    void bootstrap();
  }, [loadWorkspaceDocs]);

  const handleUpdateConfig = (next: RuntimePipelineConfig) => {
    setConfig(next);
    try {
      localStorage.setItem(CONFIG_STORAGE_KEY, JSON.stringify(next));
    } catch {
      // Ignore storage quota issues
    }
  };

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
    await apiClient.deleteDocument(activeWorkspaceId, docId);
    await Promise.all([loadWorkspaceDocs(activeWorkspaceId), refreshWorkspaces()]);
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

  if (!catalog || !config) {
    return (
      <div className="flex h-screen items-center justify-center bg-slate-950 text-sm text-slate-400">
        {bannerError ? `Error: ${bannerError}` : 'Loading Nexus RAG Workbench...'}
      </div>
    );
  }

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-slate-950">
      {bannerError && (
        <div className="flex items-center justify-between bg-rose-950/90 px-4 py-2 text-xs text-rose-200 border-b border-rose-800">
          <span>{bannerError}</span>
          <button
            type="button"
            onClick={() => setBannerError(null)}
            className="rounded px-2 py-0.5 hover:bg-rose-900"
          >
            Dismiss
          </button>
        </div>
      )}

      <div className="flex min-h-0 flex-1 overflow-hidden">
        <Sidebar
          workspaces={workspaces}
          activeWorkspaceId={activeWorkspaceId}
          profiles={profiles}
          activeProfileId={activeProfileId}
          documents={documents}
          isUploading={isUploading}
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
          isStreaming={isStreaming}
          drawerOpen={drawerOpen}
          onToggleDrawer={() => setDrawerOpen((v) => !v)}
          onSendQuestion={handleSendQuestion}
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
            workspaceId={activeWorkspaceId}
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
