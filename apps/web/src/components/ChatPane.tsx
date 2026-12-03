import React, { useEffect, useRef, useState } from 'react';
import type {
  Citation,
  DomainProfile,
  RuntimePipelineConfig,
  TelemetryTrace,
} from '@nexus-rag/shared';
import {
  Activity,
  Bot,
  ChevronDown,
  ChevronUp,
  Download,
  FilePlus2,
  Send,
  ShieldAlert,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  User,
} from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import type { SampleDatasetSummary } from '../api/client';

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
  onToggleDrawer: () => void;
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
  onToggleDrawer,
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
    <main className="flex min-w-0 flex-1 flex-col bg-slate-950">
      {/* Top Bar */}
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 bg-slate-900/40 px-5 py-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <h2 className="truncate text-sm font-semibold text-white">{workspaceName}</h2>
            {activeProfile && (
              <span className="rounded-full bg-indigo-500/15 px-2.5 py-0.5 text-[11px] font-medium text-indigo-300 ring-1 ring-indigo-500/30">
                {activeProfile.name}
              </span>
            )}
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2 text-[11px] text-slate-400">
            <span>
              LLM: <strong className="text-slate-200">{config.llm.provider}</strong>/{config.llm.model}
            </span>
            <span>·</span>
            <span>
              Embed: <strong className="text-slate-200">{config.embedding.provider}</strong>
            </span>
            <span>·</span>
            <span>
              Store: <strong className="text-slate-200">{config.vectorStore.provider}</strong>
            </span>
            <span>·</span>
            <span>
              Retrieval: <strong className="text-slate-200">{config.retrieval.mode}</strong> (k={config.retrieval.topK})
            </span>
          </div>
        </div>

        <div className="flex items-center gap-2">
          {turns.length > 0 && (
            <>
              <button
                type="button"
                onClick={onExportMarkdown}
                title="Export chat & citations as Markdown"
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
              >
                <Download className="h-3.5 w-3.5" /> Export
              </button>
              <button
                type="button"
                onClick={onClearChat}
                title="Clear workspace chat history"
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
              >
                <Trash2 className="h-3.5 w-3.5" /> Clear
              </button>
            </>
          )}
          <button
            type="button"
            onClick={onToggleDrawer}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
          >
            <SlidersHorizontal className="h-3.5 w-3.5 text-indigo-400" />
            {drawerOpen ? 'Hide Engine & Evals' : 'Engine, Telemetry & Evals'}
          </button>
        </div>
      </header>

      {/* Messages Area */}
      <div ref={scrollRef} className="flex-1 space-y-5 overflow-y-auto px-5 py-6">
        {turns.length === 0 ? (
          <div className="mx-auto mt-10 max-w-2xl rounded-2xl border border-slate-800 bg-slate-900/40 p-6">
            <div className="flex items-center gap-2 text-indigo-400">
              <Sparkles className="h-5 w-5" />
              <h3 className="text-base font-semibold text-white">
                Ready to Query Your Knowledge Base
              </h3>
            </div>
            <p className="mt-2 text-xs leading-relaxed text-slate-400">
              Upload documents or paste text on the left, switch LLM / Embedding / Vector Store
              adapters dynamically in the Engine drawer, and ask grounded questions below.
            </p>

            {!hasDocuments && samples.length > 0 && (
              <div className="mt-4">
                <span className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                  Quick Demo — Seed a Sample Knowledge Base (1 Click)
                </span>
                <div className="mt-2 grid gap-2 sm:grid-cols-3">
                  {samples.map((s) => (
                    <button
                      key={s.id}
                      type="button"
                      disabled={isUploading}
                      onClick={() => void onSeedSample(s.id)}
                      className="flex flex-col rounded-xl border border-slate-800 bg-slate-950/80 p-3 text-left transition hover:border-indigo-500/60 hover:bg-slate-900 disabled:opacity-50"
                    >
                      <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-indigo-300">
                        <FilePlus2 className="h-3.5 w-3.5" />
                        {s.title}
                      </span>
                      <span className="mt-1 text-[11px] leading-snug text-slate-400">
                        {s.description}
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {activeProfile && activeProfile.suggestedPrompts.length > 0 && (
              <div className="mt-4">
                <span className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                  Try a prompt for {activeProfile.name}
                </span>
                <div className="mt-2 grid gap-2">
                  {activeProfile.suggestedPrompts.map((prompt) => (
                    <button
                      key={prompt}
                      type="button"
                      onClick={() => void onSendQuestion(prompt)}
                      className="rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 text-left text-xs text-slate-300 transition hover:border-indigo-500/50 hover:text-white"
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
                className={`mx-auto flex max-w-3xl gap-3 ${isUser ? 'justify-end' : 'justify-start'}`}
              >
                {!isUser && (
                  <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-indigo-600/20 text-indigo-400 ring-1 ring-indigo-500/30">
                    <Bot className="h-4 w-4" />
                  </div>
                )}

                <div
                  className={`max-w-[85%] rounded-2xl px-4 py-3 text-sm ${
                    isUser
                      ? 'bg-indigo-600 text-white'
                      : 'border border-slate-800 bg-slate-900/70 text-slate-100'
                  }`}
                >
                  {turn.error ? (
                    <div className="flex items-start gap-2 text-xs text-rose-300">
                      <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
                      <span>{turn.error}</span>
                    </div>
                  ) : isUser ? (
                    <p className="whitespace-pre-wrap text-sm">{turn.content}</p>
                  ) : (
                    <div className="markdown-body text-sm">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>
                        {turn.content || (isStreaming ? 'Thinking...' : '')}
                      </ReactMarkdown>
                    </div>
                  )}

                  {/* Citations & Telemetry Pill Row */}
                  {!isUser && (turn.citations?.length || turn.telemetry) && (
                    <div className="mt-3 border-t border-slate-800/80 pt-2.5">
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
                            className="inline-flex items-center gap-1 rounded-md bg-slate-800 px-2 py-1 text-indigo-300 hover:bg-slate-700"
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
                            className="inline-flex items-center gap-1.5 rounded-md bg-slate-800/70 px-2 py-1 text-slate-300 hover:bg-slate-800"
                          >
                            <Activity className="h-3 w-3 text-emerald-400" />
                            <span>{turn.telemetry.totalMs}ms</span>
                            {turn.telemetry.cacheHit && (
                              <span className="rounded bg-emerald-500/20 px-1 text-[10px] text-emerald-300">
                                CACHE HIT
                              </span>
                            )}
                            {turn.telemetry.guardrailTriggered && (
                              <span className="rounded bg-amber-500/20 px-1 text-[10px] text-amber-300">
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
                              className="rounded-lg border border-slate-800 bg-slate-950/80 p-2.5 text-xs"
                            >
                              <div className="flex items-center justify-between gap-2">
                                <span className="font-semibold text-indigo-300">
                                  [{c.ref}] {c.filename} (chunk #{c.chunkIndex})
                                </span>
                                <span className="text-[10px] text-slate-400">
                                  score {c.score}
                                  {c.vectorScore !== undefined ? ` · vec ${c.vectorScore}` : ''}
                                  {c.bm25Score !== undefined ? ` · bm25 ${c.bm25Score}` : ''}
                                </span>
                              </div>
                              <p className="mt-1.5 whitespace-pre-wrap text-[11px] leading-relaxed text-slate-300">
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
                  <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-slate-800 text-slate-300">
                    <User className="h-4 w-4" />
                  </div>
                )}
              </div>
            );
          })
        )}
      </div>

      {/* Prompt Composer */}
      <form
        onSubmit={handleSubmit}
        className="border-t border-slate-800 bg-slate-900/40 px-5 py-3.5"
      >
        <div className="mx-auto flex max-w-3xl items-center gap-2">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask anything grounded in this workspace's documents..."
            disabled={isStreaming}
            className="flex-1 rounded-xl border border-slate-700 bg-slate-950 px-4 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none disabled:opacity-60"
          />
          <button
            type="submit"
            disabled={isStreaming || !input.trim()}
            className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            <Send className="h-4 w-4" />
            {isStreaming ? 'Running...' : 'Ask'}
          </button>
        </div>
      </form>
    </main>
  );
};
