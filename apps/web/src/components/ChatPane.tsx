import React, { useEffect, useRef, useState } from 'react';
import type {
  Citation,
  DomainProfile,
  RuntimePipelineConfig,
  TelemetryTrace,
} from '@nexus-rag/shared';
import {
  Activity,
  AlertTriangle,
  Bot,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Download,
  FilePlus2,
  Loader2,
  Lock,
  Menu,
  Moon,
  Send,
  ShieldAlert,
  SlidersHorizontal,
  Sparkles,
  Sun,
  Trash2,
  User,
  XCircle,
} from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import type { ProviderProbeResult, SampleDatasetSummary } from '../api/client';

export interface UiChatTurn {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  citations?: Citation[];
  telemetry?: TelemetryTrace;
  error?: string;
}

interface ChatPaneProps {
  workspaceName: string;
  activeProfile?: DomainProfile;
  config: RuntimePipelineConfig;
  turns: UiChatTurn[];
  samples: SampleDatasetSummary[];
  hasDocuments: boolean;
  isUploading: boolean;
  isStreaming: boolean;
  drawerOpen: boolean;
  theme: 'dark' | 'light';
  probeResult: ProviderProbeResult | null;
  probing: boolean;
  authEnabled?: boolean;
  onLogout?: () => void;
  onToggleTheme: () => void;
  onOpenSidebarMobile: () => void;
  onToggleDrawer: () => void;
  onOpenEngine: () => void;
  onSendQuestion: (question: string) => Promise<void>;
  onSeedSample: (sampleId: string) => Promise<void>;
  onClearChat: () => void;
  onExportMarkdown: () => void;
  onSelectTelemetry: (telemetry: TelemetryTrace) => void;
}

export const ChatPane: React.FC<ChatPaneProps> = ({
  workspaceName,
  activeProfile,
  config,
  turns,
  samples,
  hasDocuments,
  isUploading,
  isStreaming,
  drawerOpen,
  theme,
  probeResult,
  probing,
  authEnabled,
  onLogout,
  onToggleTheme,
  onOpenSidebarMobile,
  onToggleDrawer,
  onOpenEngine,
  onSendQuestion,
  onSeedSample,
  onClearChat,
  onExportMarkdown,
  onSelectTelemetry,
}) => {
  const [input, setInput] = useState('');
  const [expandedCitations, setExpandedCitations] = useState<Record<string, boolean>>({});
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' });
  }, [turns]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || isStreaming) return;
    const q = input.trim();
    setInput('');
    await onSendQuestion(q);
  };

  return (
    <main className="flex min-w-0 flex-1 flex-col bg-slate-50 dark:bg-slate-950">
      {/* Top Bar */}
      <header className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-white/90 px-3 py-2.5 dark:border-slate-800 dark:bg-slate-900/40 sm:px-5 sm:py-3">
        <div className="flex min-w-0 items-start gap-2.5">
          <button
            type="button"
            onClick={onOpenSidebarMobile}
            aria-label="Open workspaces and documents"
            className="mt-0.5 rounded-lg border border-slate-300 bg-white p-1.5 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800 lg:hidden"
          >
            <Menu className="h-4 w-4" />
          </button>

          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-1.5 sm:gap-2">
              <h2 className="truncate text-sm font-semibold text-slate-900 dark:text-white">
                {workspaceName}
              </h2>
              {activeProfile && (
                <span className="rounded-full bg-indigo-50 px-2 py-0.5 text-[10px] font-medium text-indigo-700 ring-1 ring-indigo-500/30 dark:bg-indigo-500/15 dark:text-indigo-300 sm:px-2.5 sm:text-[11px]">
                  {activeProfile.name}
                </span>
              )}
            </div>
            <div className="mt-1 hidden flex-wrap items-center gap-2 text-[11px] text-slate-500 dark:text-slate-400 sm:flex">
              <span>
                LLM: <strong className="text-slate-800 dark:text-slate-200">{config.llm.provider}</strong>/{config.llm.model}
              </span>
              <span>·</span>
              <span>
                Embed: <strong className="text-slate-800 dark:text-slate-200">{config.embedding.provider}</strong>
              </span>
              <span>·</span>
              <span>
                Store: <strong className="text-slate-800 dark:text-slate-200">{config.vectorStore.provider}</strong>
              </span>
              <span>·</span>
              <span>
                Retrieval: <strong className="text-slate-800 dark:text-slate-200">{config.retrieval.mode}</strong> (k={config.retrieval.topK})
              </span>
            </div>

            <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-[10px]">
              {probing ? (
                <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2 py-0.5 font-medium text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                  <Loader2 className="h-2.5 w-2.5 animate-spin text-indigo-500" />
                  Checking stack...
                </span>
              ) : probeResult ? (
                [
                  { label: 'LLM', stage: probeResult.llm },
                  { label: 'Embed', stage: probeResult.embedding },
                  { label: 'Store', stage: probeResult.vectorStore },
                ].map(({ label, stage }) => (
                  <button
                    key={label}
                    type="button"
                    onClick={onOpenEngine}
                    title={`${label} (${stage.provider}): ${stage.detail} (${stage.latencyMs}ms)`}
                    className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 font-medium transition ${
                      stage.ok
                        ? 'bg-emerald-50 text-emerald-700 ring-1 ring-emerald-500/30 hover:bg-emerald-100 dark:bg-emerald-500/10 dark:text-emerald-300'
                        : 'bg-rose-50 text-rose-700 ring-1 ring-rose-500/30 hover:bg-rose-100 dark:bg-rose-500/10 dark:text-rose-300'
                    }`}
                  >
                    {stage.ok ? (
                      <CheckCircle2 className="h-2.5 w-2.5" />
                    ) : (
                      <XCircle className="h-2.5 w-2.5" />
                    )}
                    <span>
                      {label}: {stage.ok ? 'Ready' : 'Issue'}
                    </span>
                  </button>
                ))
              ) : null}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-1.5 sm:gap-2">
          {turns.length > 0 && (
            <>
              <button
                type="button"
                onClick={onExportMarkdown}
                title="Export chat & citations as Markdown"
                className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300 dark:hover:bg-slate-800 sm:px-2.5"
              >
                <Download className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">Export</span>
              </button>
              <button
                type="button"
                onClick={onClearChat}
                title="Clear workspace chat history"
                className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300 dark:hover:bg-slate-800 sm:px-2.5"
              >
                <Trash2 className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">Clear</span>
              </button>
            </>
          )}

          <button
            type="button"
            onClick={onToggleTheme}
            title={theme === 'dark' ? 'Switch to Light theme' : 'Switch to Dark theme'}
            aria-label="Toggle color theme"
            className="inline-flex items-center justify-center rounded-lg border border-slate-300 bg-white p-1.5 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
          >
            {theme === 'dark' ? (
              <Sun className="h-3.5 w-3.5 text-amber-400" />
            ) : (
              <Moon className="h-3.5 w-3.5 text-indigo-600" />
            )}
          </button>

          <button
            type="button"
            onClick={onToggleDrawer}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800 sm:px-3"
          >
            <SlidersHorizontal className="h-3.5 w-3.5 text-indigo-600 dark:text-indigo-400" />
            <span className="hidden md:inline">
              {drawerOpen ? 'Hide Engine & Evals' : 'Engine, Telemetry & Evals'}
            </span>
            <span className="md:hidden">Engine</span>
          </button>

          {authEnabled && onLogout && (
            <button
              type="button"
              onClick={onLogout}
              title="Lock workbench & sign out"
              aria-label="Lock workbench"
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              <Lock className="h-3.5 w-3.5 text-slate-500 dark:text-slate-400" />
              <span className="hidden sm:inline">Lock</span>
            </button>
          )}
        </div>
      </header>

      {/* Messages Area */}
      <div ref={scrollRef} className="flex-1 space-y-4 overflow-y-auto px-3 py-4 sm:space-y-5 sm:px-5 sm:py-6">
        {turns.length === 0 ? (
          <div className="mx-auto mt-2 max-w-2xl rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900/40 sm:mt-8 sm:p-6">
            <div className="flex items-center gap-2 text-indigo-600 dark:text-indigo-400">
              <Sparkles className="h-5 w-5" />
              <h3 className="text-base font-semibold text-slate-900 dark:text-white">
                Ready to Query Your Knowledge Base
              </h3>
            </div>
            <p className="mt-2 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
              Upload documents or paste text from the sidebar, switch LLM / Embedding / Vector
              Store adapters dynamically in the Engine drawer, and ask grounded questions below.
            </p>

            {!hasDocuments && samples.length > 0 && (
              <div className="mt-4">
                <span className="text-[11px] font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  Quick Demo — Seed a Sample Knowledge Base (1 Click)
                </span>
                <div className="mt-2 grid gap-2 sm:grid-cols-3">
                  {samples.map((s) => (
                    <button
                      key={s.id}
                      type="button"
                      disabled={isUploading}
                      onClick={() => void onSeedSample(s.id)}
                      className="flex flex-col rounded-xl border border-slate-200 bg-slate-50 p-3 text-left transition hover:border-indigo-500/60 hover:bg-indigo-50/40 disabled:opacity-50 dark:border-slate-800 dark:bg-slate-950/80 dark:hover:bg-slate-900"
                    >
                      <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-indigo-600 dark:text-indigo-300">
                        <FilePlus2 className="h-3.5 w-3.5 shrink-0" />
                        {s.title}
                      </span>
                      <span className="mt-1 text-[11px] leading-snug text-slate-600 dark:text-slate-400">
                        {s.description}
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {activeProfile && activeProfile.suggestedPrompts.length > 0 && (
              <div className="mt-4">
                <span className="text-[11px] font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  Try a prompt for {activeProfile.name}
                </span>
                <div className="mt-2 grid gap-2">
                  {activeProfile.suggestedPrompts.map((prompt) => (
                    <button
                      key={prompt}
                      type="button"
                      onClick={() => void onSendQuestion(prompt)}
                      className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-left text-xs text-slate-700 transition hover:border-indigo-500/50 hover:text-slate-950 dark:border-slate-800 dark:bg-slate-950/70 dark:text-slate-300 dark:hover:text-white"
                    >
                      {prompt}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        ) : (
          turns.map((turn) => {
            const isUser = turn.role === 'user';
            const showCites = expandedCitations[turn.id] ?? false;

            return (
              <div
                key={turn.id}
                className={`mx-auto flex max-w-3xl gap-2 sm:gap-3 ${isUser ? 'justify-end' : 'justify-start'}`}
              >
                {!isUser && (
                  <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-indigo-100 text-indigo-600 ring-1 ring-indigo-500/20 dark:bg-indigo-600/20 dark:text-indigo-400 dark:ring-indigo-500/30">
                    <Bot className="h-4 w-4" />
                  </div>
                )}

                <div
                  className={`max-w-[90%] rounded-2xl px-3.5 py-2.5 text-sm sm:max-w-[85%] sm:px-4 sm:py-3 ${
                    isUser
                      ? 'bg-indigo-600 text-white'
                      : 'border border-slate-200 bg-white text-slate-900 shadow-sm dark:border-slate-800 dark:bg-slate-900/70 dark:text-slate-100'
                  }`}
                >
                  {turn.error ? (
                    <div className="flex items-start gap-2 text-xs text-rose-600 dark:text-rose-300">
                      <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
                      <span>{turn.error}</span>
                    </div>
                  ) : isUser ? (
                    <p className="whitespace-pre-wrap text-sm">{turn.content}</p>
                  ) : (
                    <div className="markdown-body text-sm">
                      <ReactMarkdown
                        remarkPlugins={[remarkGfm]}
                        urlTransform={(url) => {
                          const normalized = url.trim().toLowerCase();
                          if (
                            normalized.startsWith('http://') ||
                            normalized.startsWith('https://') ||
                            normalized.startsWith('mailto:') ||
                            normalized.startsWith('#') ||
                            normalized.startsWith('/')
                          ) {
                            return url;
                          }
                          return '';
                        }}
                      >
                        {turn.content || (isStreaming ? 'Thinking...' : '')}
                      </ReactMarkdown>
                    </div>
                  )}

                  {/* Citations & Telemetry Pill Row */}
                  {!isUser && (turn.citations?.length || turn.telemetry) && (
                    <div className="mt-3 border-t border-slate-200 pt-2.5 dark:border-slate-800/80">
                      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                        {turn.citations && turn.citations.length > 0 ? (
                          <button
                            type="button"
                            onClick={() =>
                              setExpandedCitations((prev) => ({
                                ...prev,
                                [turn.id]: !showCites,
                              }))
                            }
                            className="inline-flex items-center gap-1 rounded-md bg-indigo-50 px-2 py-1 font-medium text-indigo-700 hover:bg-indigo-100 dark:bg-slate-800 dark:text-indigo-300 dark:hover:bg-slate-700"
                          >
                            {turn.citations.length} Grounded Sources
                            {showCites ? (
                              <ChevronUp className="h-3 w-3" />
                            ) : (
                              <ChevronDown className="h-3 w-3" />
                            )}
                          </button>
                        ) : (
                          <span className="text-slate-500">0 sources</span>
                        )}

                        {turn.telemetry && (
                          <button
                            type="button"
                            onClick={() => onSelectTelemetry(turn.telemetry!)}
                            className="inline-flex items-center gap-1.5 rounded-md bg-slate-100 px-2 py-1 text-slate-700 hover:bg-slate-200 dark:bg-slate-800/70 dark:text-slate-300 dark:hover:bg-slate-800"
                          >
                            <Activity className="h-3 w-3 text-emerald-600 dark:text-emerald-400" />
                            <span>{turn.telemetry.totalMs}ms</span>
                            {turn.telemetry.steps.some((s) => s.kind === 'tool_call') && (
                              <span className="rounded bg-indigo-100 px-1 text-[10px] font-medium text-indigo-700 dark:bg-indigo-500/20 dark:text-indigo-300">
                                {turn.telemetry.steps.filter((s) => s.kind === 'tool_call').length}{' '}
                                TOOL(S)
                              </span>
                            )}
                            {turn.telemetry.steps.some((s) => s.step === 'verifier_subagent') && (
                              <span className="rounded bg-emerald-100 px-1 text-[10px] font-medium text-emerald-700 dark:bg-emerald-500/20 dark:text-emerald-300">
                                VERIFIED
                              </span>
                            )}
                            {turn.telemetry.cacheHit && (
                              <span className="rounded bg-emerald-100 px-1 text-[10px] font-medium text-emerald-700 dark:bg-emerald-500/20 dark:text-emerald-300">
                                CACHE HIT
                              </span>
                            )}
                            {turn.telemetry.guardrailTriggered && (
                              <span className="rounded bg-amber-100 px-1 text-[10px] font-medium text-amber-800 dark:bg-amber-500/20 dark:text-amber-300">
                                GUARDRAIL
                              </span>
                            )}
                          </button>
                        )}
                      </div>

                      {showCites && turn.citations && (
                        <div className="mt-2.5 space-y-2">
                          {turn.citations.map((c) => (
                            <div
                              key={c.chunkId}
                              className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-xs dark:border-slate-800 dark:bg-slate-950/80"
                            >
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <span className="font-semibold text-indigo-700 dark:text-indigo-300">
                                  [{c.ref}] {c.filename} (chunk #{c.chunkIndex})
                                </span>
                                <span className="text-[10px] text-slate-500 dark:text-slate-400">
                                  score {c.score}
                                  {c.vectorScore !== undefined ? ` · vec ${c.vectorScore}` : ''}
                                  {c.bm25Score !== undefined ? ` · bm25 ${c.bm25Score}` : ''}
                                </span>
                              </div>
                              <p className="mt-1.5 whitespace-pre-wrap text-[11px] leading-relaxed text-slate-700 dark:text-slate-300">
                                {c.excerpt}
                              </p>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>

                {isUser && (
                  <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-slate-200 text-slate-700 dark:bg-slate-800 dark:text-slate-300">
                    <User className="h-4 w-4" />
                  </div>
                )}
              </div>
            );
          })
        )}
      </div>

      {/* Auto-detected Stack Issue Warning */}
      {probeResult &&
        (!probeResult.llm.ok || !probeResult.embedding.ok || !probeResult.vectorStore.ok) && (
          <div className="border-t border-amber-300/70 bg-amber-50 px-3 py-2 text-[11px] text-amber-900 dark:border-amber-800/70 dark:bg-amber-950/60 dark:text-amber-200 sm:px-5">
            <div className="mx-auto flex max-w-3xl flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
                <span>
                  {[
                    !probeResult.llm.ok ? `LLM (${probeResult.llm.provider}): ${probeResult.llm.detail}` : null,
                    !probeResult.embedding.ok
                      ? `Embed (${probeResult.embedding.provider}): ${probeResult.embedding.detail}`
                      : null,
                    !probeResult.vectorStore.ok
                      ? `Store (${probeResult.vectorStore.provider}): ${probeResult.vectorStore.detail}`
                      : null,
                  ]
                    .filter(Boolean)
                    .join(' · ')}
                </span>
              </div>
              <button
                type="button"
                onClick={onOpenEngine}
                className="shrink-0 rounded-md bg-amber-200/70 px-2 py-0.5 font-medium text-amber-900 hover:bg-amber-300/70 dark:bg-amber-500/20 dark:text-amber-200 dark:hover:bg-amber-500/30"
              >
                Open Engine Config
              </button>
            </div>
          </div>
        )}

      {/* Prompt Composer */}
      <form
        onSubmit={handleSubmit}
        className="border-t border-slate-200 bg-white/90 px-3 py-2.5 dark:border-slate-800 dark:bg-slate-900/40 sm:px-5 sm:py-3.5"
      >
        <div className="mx-auto flex max-w-3xl items-center gap-2">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask anything grounded in this workspace..."
            disabled={isStreaming}
            className="min-w-0 flex-1 rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-sm text-slate-900 placeholder-slate-400 focus:border-indigo-500 focus:outline-none disabled:opacity-60 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100 dark:placeholder-slate-500 sm:px-4 sm:py-2.5"
          />
          <button
            type="submit"
            disabled={isStreaming || !input.trim()}
            className="inline-flex shrink-0 items-center gap-1.5 rounded-xl bg-indigo-600 px-3.5 py-2 text-sm font-medium text-white hover:bg-indigo-500 disabled:opacity-50 sm:px-4 sm:py-2.5"
          >
            <Send className="h-4 w-4" />
            <span className="hidden sm:inline">{isStreaming ? 'Running...' : 'Ask'}</span>
          </button>
        </div>
      </form>
    </main>
  );
};
