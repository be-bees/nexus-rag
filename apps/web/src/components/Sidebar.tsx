import React, { useRef, useState } from 'react';
import type { DocumentRecord, DomainProfile, Workspace } from '@nexus-rag/shared';
import {
  FileText,
  FolderPlus,
  Layers,
  Plus,
  Sparkles,
  Trash2,
  Upload,
  X,
} from 'lucide-react';

interface SidebarProps {
  workspaces: Workspace[];
  activeWorkspaceId: string;
  profiles: DomainProfile[];
  activeProfileId: string;
  documents: DocumentRecord[];
  isUploading: boolean;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  onSelectWorkspace: (id: string) => void;
  onCreateWorkspace: (name: string, profileId: string) => Promise<void>;
  onDeleteWorkspace: (id: string) => Promise<void>;
  onChangeProfile: (profileId: string) => void;
  onCreateProfile: (profile: DomainProfile) => Promise<void>;
  onUploadFiles: (files: FileList) => Promise<void>;
  onIngestText: (filename: string, content: string) => Promise<void>;
  onDeleteDocument: (docId: string) => Promise<void>;
}

export const Sidebar: React.FC<SidebarProps> = ({
  workspaces,
  activeWorkspaceId,
  profiles,
  activeProfileId,
  documents,
  isUploading,
  mobileOpen,
  onCloseMobile,
  onSelectWorkspace,
  onCreateWorkspace,
  onDeleteWorkspace,
  onChangeProfile,
  onCreateProfile,
  onUploadFiles,
  onIngestText,
  onDeleteDocument,
}) => {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [newWsName, setNewWsName] = useState('');
  const [showNewWs, setShowNewWs] = useState(false);

  const [showPasteModal, setShowPasteModal] = useState(false);
  const [pasteFilename, setPasteFilename] = useState('notes.md');
  const [pasteContent, setPasteContent] = useState('');

  const [showProfileModal, setShowProfileModal] = useState(false);
  const [customProfName, setCustomProfName] = useState('');
  const [customProfDesc, setCustomProfDesc] = useState('');
  const [customProfPrompt, setCustomProfPrompt] = useState(
    'You are a specialized document assistant. Cite every answer strictly using [S1], [S2].'
  );

  const activeProfile = profiles.find((p) => p.id === activeProfileId);

  const handleCreateWs = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newWsName.trim()) return;
    await onCreateWorkspace(newWsName.trim(), activeProfileId);
    setNewWsName('');
    setShowNewWs(false);
  };

  const handlePasteSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!pasteContent.trim()) return;
    await onIngestText(pasteFilename.trim() || 'pasted-note.md', pasteContent);
    setPasteContent('');
    setShowPasteModal(false);
  };

  const handleCreateProfile = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!customProfName.trim() || customProfPrompt.trim().length < 10) return;
    const id = customProfName
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-|-$/g, '')
      .slice(0, 32);
    await onCreateProfile({
      schemaVersion: '1.0',
      id: `${id || 'custom'}-${Date.now().toString(36)}`,
      name: customProfName.trim(),
      description: customProfDesc.trim() || 'Custom runtime domain profile',
      systemPrompt: customProfPrompt.trim(),
      defaultChunkingStrategy: 'recursive',
      defaultRetrievalMode: 'hybrid',
      suggestedPrompts: ['Summarize the uploaded documents with citations.'],
      isBuiltIn: false,
    });
    setCustomProfName('');
    setCustomProfDesc('');
    setShowProfileModal(false);
  };

  return (
    <>
      {mobileOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/50 backdrop-blur-sm lg:hidden"
          onClick={onCloseMobile}
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-40 flex h-full w-[86vw] max-w-xs shrink-0 flex-col border-r border-slate-200 bg-white transition-transform duration-200 dark:border-slate-800 dark:bg-slate-900 lg:static lg:w-80 lg:translate-x-0 lg:bg-white/90 lg:dark:bg-slate-900/70 ${
          mobileOpen ? 'translate-x-0 shadow-2xl' : '-translate-x-full'
        }`}
      >
        {/* Brand Header */}
        <div className="flex items-center justify-between gap-2.5 border-b border-slate-200 px-4 py-3.5 dark:border-slate-800">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600 text-white shadow-sm shadow-indigo-500/30">
              <Layers className="h-4 w-4" />
            </div>
            <div>
              <h1 className="text-sm font-semibold tracking-tight text-slate-900 dark:text-white">
                Nexus RAG
              </h1>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                Plug-and-Play Intelligence Workbench
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close sidebar"
            className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-slate-800 lg:hidden"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-5 overflow-y-auto p-4">
          {/* Workspaces */}
          <section>
            <div className="mb-2 flex items-center justify-between">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Workspaces
              </span>
              <button
                type="button"
                onClick={() => setShowNewWs((v) => !v)}
                className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium text-indigo-600 hover:bg-indigo-50 dark:text-indigo-400 dark:hover:bg-slate-800"
              >
                <FolderPlus className="h-3.5 w-3.5" /> New
              </button>
            </div>

            {showNewWs && (
              <form onSubmit={handleCreateWs} className="mb-2 flex gap-1.5">
                <input
                  type="text"
                  value={newWsName}
                  onChange={(e) => setNewWsName(e.target.value)}
                  placeholder="Workspace name..."
                  className="w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
                />
                <button
                  type="submit"
                  className="rounded-md bg-indigo-600 px-2.5 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
                >
                  Add
                </button>
              </form>
            )}

            <div className="space-y-1">
              {workspaces.map((ws) => {
                const active = ws.id === activeWorkspaceId;
                return (
                  <div
                    key={ws.id}
                    className={`group flex items-center justify-between rounded-lg px-2.5 py-2 text-xs transition ${
                      active
                        ? 'bg-indigo-50 text-indigo-900 ring-1 ring-indigo-500/40 dark:bg-indigo-600/20 dark:text-indigo-200'
                        : 'text-slate-700 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800/70'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => {
                        onSelectWorkspace(ws.id);
                        onCloseMobile();
                      }}
                      className="flex flex-1 flex-col text-left"
                    >
                      <span className="truncate font-medium">{ws.name}</span>
                      <span className="text-[10px] text-slate-500 dark:text-slate-400">
                        {ws.documentCount} docs · {ws.chunkCount} chunks
                      </span>
                    </button>
                    {ws.id !== 'default' && (
                      <button
                        type="button"
                        onClick={() => onDeleteWorkspace(ws.id)}
                        title="Delete workspace"
                        className="rounded p-1 text-slate-400 opacity-100 transition hover:text-rose-500 lg:opacity-0 lg:group-hover:opacity-100"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    )}
                  </div>
                );
              })}
            </div>
          </section>

          {/* Dynamic Domain Profile */}
          <section>
            <div className="mb-2 flex items-center justify-between">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Domain Profile
              </span>
              <button
                type="button"
                onClick={() => setShowProfileModal(true)}
                className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium text-indigo-600 hover:bg-indigo-50 dark:text-indigo-400 dark:hover:bg-slate-800"
              >
                <Plus className="h-3 w-3" /> Custom
              </button>
            </div>
            <select
              value={activeProfileId}
              onChange={(e) => onChangeProfile(e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
            >
              {profiles.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name} {!p.isBuiltIn ? '(Custom)' : ''}
                </option>
              ))}
            </select>
            {activeProfile && (
              <p className="mt-1.5 text-[11px] leading-snug text-slate-500 dark:text-slate-400">
                <Sparkles className="mr-1 inline h-3 w-3 text-indigo-500 dark:text-indigo-400" />
                {activeProfile.description}
              </p>
            )}
          </section>

          {/* Ingestion Controls */}
          <section>
            <span className="mb-2 block text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Knowledge Sources
            </span>
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept=".pdf,.txt,.md,.markdown,.json,.csv,.tsv,.vtt,.srt,.log,.yaml,.yml,.ts,.tsx,.py,.go,.rs,.java,.sql"
              className="hidden"
              onChange={(e) => {
                if (e.target.files && e.target.files.length > 0) {
                  void onUploadFiles(e.target.files);
                  e.target.value = '';
                }
              }}
            />
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                disabled={isUploading}
                onClick={() => fileInputRef.current?.click()}
                className="flex items-center justify-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-2 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
              >
                <Upload className="h-3.5 w-3.5" />
                {isUploading ? 'Ingesting...' : 'Upload Files'}
              </button>
              <button
                type="button"
                disabled={isUploading}
                onClick={() => setShowPasteModal(true)}
                className="flex items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-slate-100 px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-200 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-800/80 dark:text-slate-200 dark:hover:bg-slate-800"
              >
                <Plus className="h-3.5 w-3.5" />
                Paste Text
              </button>
            </div>
            <p className="mt-1.5 text-[10px] text-slate-500">
              Supports PDF, MD, TXT, JSON, CSV, VTT/SRT transcripts, and code files.
            </p>

            {/* Uploaded Docs List */}
            <div className="mt-3 space-y-1.5">
              {documents.length === 0 ? (
                <div className="rounded-lg border border-dashed border-slate-300 p-3 text-center text-[11px] text-slate-500 dark:border-slate-800">
                  No documents indexed yet. Upload a file or paste text to begin.
                </div>
              ) : (
                documents.map((doc) => (
                  <div
                    key={doc.id}
                    className="group flex items-start justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50 p-2 text-xs dark:border-slate-800/80 dark:bg-slate-950/60"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-1.5">
                        <FileText className="h-3.5 w-3.5 shrink-0 text-indigo-500 dark:text-indigo-400" />
                        <span className="truncate font-medium text-slate-800 dark:text-slate-200">
                          {doc.filename}
                        </span>
                      </div>
                      <div className="mt-1 flex flex-wrap gap-1 text-[10px] text-slate-600 dark:text-slate-400">
                        <span className="rounded bg-slate-200/80 px-1.5 py-0.5 dark:bg-slate-800">
                          {doc.chunkCount} chunks
                        </span>
                        <span className="rounded bg-slate-200/80 px-1.5 py-0.5 dark:bg-slate-800">
                          {doc.vectorStore}
                        </span>
                        <span className="rounded bg-slate-200/80 px-1.5 py-0.5 dark:bg-slate-800">
                          {doc.embeddingDimensions}d
                        </span>
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => onDeleteDocument(doc.id)}
                      className="rounded p-1 text-slate-400 opacity-100 transition hover:text-rose-500 lg:opacity-0 lg:group-hover:opacity-100"
                      title="Remove document"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))
              )}
            </div>
          </section>
        </div>

        {/* Paste Text Modal */}
        {showPasteModal && (
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
            <form
              onSubmit={handlePasteSubmit}
              className="max-h-[90dvh] w-full max-w-lg overflow-y-auto rounded-xl border border-slate-200 bg-white p-5 shadow-2xl dark:border-slate-800 dark:bg-slate-900"
            >
              <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
                Paste Text, Transcript, or Code
              </h3>
              <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                Indexed with your active chunking, embedding, and vector store settings.
              </p>
              <div className="mt-3 space-y-3">
                <input
                  type="text"
                  value={pasteFilename}
                  onChange={(e) => setPasteFilename(e.target.value)}
                  placeholder="Filename (e.g. meeting-notes.txt, resume.md)"
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
                />
                <textarea
                  rows={8}
                  value={pasteContent}
                  onChange={(e) => setPasteContent(e.target.value)}
                  placeholder="Paste content here..."
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
                />
              </div>
              <div className="mt-4 flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setShowPasteModal(false)}
                  className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={isUploading}
                  className="rounded-lg bg-indigo-600 px-4 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
                >
                  {isUploading ? 'Ingesting...' : 'Ingest Text'}
                </button>
              </div>
            </form>
          </div>
        )}

        {/* Custom Domain Profile Modal */}
        {showProfileModal && (
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
            <form
              onSubmit={handleCreateProfile}
              className="max-h-[90dvh] w-full max-w-lg overflow-y-auto rounded-xl border border-slate-200 bg-white p-5 shadow-2xl dark:border-slate-800 dark:bg-slate-900"
            >
              <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
                Create Custom Domain Profile
              </h3>
              <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                Plug in a new domain persona & grounding instructions without editing code.
              </p>
              <div className="mt-3 space-y-3">
                <input
                  type="text"
                  required
                  value={customProfName}
                  onChange={(e) => setCustomProfName(e.target.value)}
                  placeholder="Profile Name (e.g. Clinical Trial Reviewer)"
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
                />
                <input
                  type="text"
                  value={customProfDesc}
                  onChange={(e) => setCustomProfDesc(e.target.value)}
                  placeholder="Short description..."
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
                />
                <textarea
                  rows={5}
                  required
                  value={customProfPrompt}
                  onChange={(e) => setCustomProfPrompt(e.target.value)}
                  placeholder="System prompt instructions..."
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
                />
              </div>
              <div className="mt-4 flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setShowProfileModal(false)}
                  className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="rounded-lg bg-indigo-600 px-4 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
                >
                  Save Profile
                </button>
              </div>
            </form>
          </div>
        )}
      </aside>
    </>
  );
};
