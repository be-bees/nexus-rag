import fs from 'node:fs/promises';
import path from 'node:path';
import {
  BUILT_IN_DOMAIN_PROFILES,
  type DocumentRecord,
  type DomainProfile,
  type Workspace,
} from '@nexus-rag/shared';
import type { MetadataStorePort } from '../../domain/ports/metadata-store.port.js';

interface MetadataSnapshot {
  schemaVersion: '1.0';
  workspaces: Workspace[];
  documents: DocumentRecord[];
  customProfiles: DomainProfile[];
}

export class JsonMetadataStore implements MetadataStorePort {
  private readonly filePath: string;
  private state: MetadataSnapshot = {
    schemaVersion: '1.0',
    workspaces: [],
    documents: [],
    customProfiles: [],
  };
  private loaded = false;

  constructor(dataDir: string) {
    this.filePath = path.join(dataDir, 'metadata.json');
  }

  private async ensureLoaded(): Promise<void> {
    if (this.loaded) return;
    try {
      const raw = await fs.readFile(this.filePath, 'utf8');
      const parsed = JSON.parse(raw) as Partial<MetadataSnapshot>;
      this.state = {
        schemaVersion: '1.0',
        workspaces: Array.isArray(parsed.workspaces) ? parsed.workspaces : [],
        documents: Array.isArray(parsed.documents) ? parsed.documents : [],
        customProfiles: Array.isArray(parsed.customProfiles) ? parsed.customProfiles : [],
      };
    } catch {
      // Seed one default workspace on fresh boot so first-time users can upload immediately
      this.state = {
        schemaVersion: '1.0',
        workspaces: [
          {
            id: 'default',
            name: 'Default Workspace',
            profileId: 'general-docs',
            createdAt: new Date().toISOString(),
            documentCount: 0,
            chunkCount: 0,
          },
        ],
        documents: [],
        customProfiles: [],
      };
      await this.persist();
    }
    this.loaded = true;
  }

  private async persist(): Promise<void> {
    await fs.mkdir(path.dirname(this.filePath), { recursive: true });
    await fs.writeFile(this.filePath, JSON.stringify(this.state, null, 2), 'utf8');
  }

  async listWorkspaces(): Promise<Workspace[]> {
    await this.ensureLoaded();
    return this.state.workspaces.map((ws) => {
      const docs = this.state.documents.filter((d) => d.workspaceId === ws.id);
      return {
        ...ws,
        documentCount: docs.length,
        chunkCount: docs.reduce((sum, d) => sum + d.chunkCount, 0),
      };
    });
  }

  async getWorkspace(id: string): Promise<Workspace | undefined> {
    const all = await this.listWorkspaces();
    return all.find((w) => w.id === id);
  }

  async saveWorkspace(workspace: Workspace): Promise<void> {
    await this.ensureLoaded();
    const idx = this.state.workspaces.findIndex((w) => w.id === workspace.id);
    if (idx >= 0) this.state.workspaces[idx] = workspace;
    else this.state.workspaces.push(workspace);
    await this.persist();
  }

  async deleteWorkspace(id: string): Promise<void> {
    await this.ensureLoaded();
    this.state.workspaces = this.state.workspaces.filter((w) => w.id !== id);
    this.state.documents = this.state.documents.filter((d) => d.workspaceId !== id);
    await this.persist();
  }

  async listDocuments(workspaceId: string): Promise<DocumentRecord[]> {
    await this.ensureLoaded();
    return this.state.documents.filter((d) => d.workspaceId === workspaceId);
  }

  async getDocument(id: string): Promise<DocumentRecord | undefined> {
    await this.ensureLoaded();
    return this.state.documents.find((d) => d.id === id);
  }

  async saveDocument(doc: DocumentRecord): Promise<void> {
    await this.ensureLoaded();
    const idx = this.state.documents.findIndex((d) => d.id === doc.id);
    if (idx >= 0) this.state.documents[idx] = doc;
    else this.state.documents.push(doc);
    await this.persist();
  }

  async deleteDocument(id: string): Promise<void> {
    await this.ensureLoaded();
    this.state.documents = this.state.documents.filter((d) => d.id !== id);
    await this.persist();
  }

  async listProfiles(): Promise<DomainProfile[]> {
    await this.ensureLoaded();
    return [...BUILT_IN_DOMAIN_PROFILES, ...this.state.customProfiles];
  }

  async getProfile(id: string): Promise<DomainProfile | undefined> {
    const all = await this.listProfiles();
    return all.find((p) => p.id === id);
  }

  async saveCustomProfile(profile: DomainProfile): Promise<void> {
    await this.ensureLoaded();
    const normalized: DomainProfile = { ...profile, isBuiltIn: false };
    const idx = this.state.customProfiles.findIndex((p) => p.id === normalized.id);
    if (idx >= 0) this.state.customProfiles[idx] = normalized;
    else this.state.customProfiles.push(normalized);
    await this.persist();
  }

  async deleteCustomProfile(id: string): Promise<void> {
    await this.ensureLoaded();
    this.state.customProfiles = this.state.customProfiles.filter((p) => p.id !== id);
    await this.persist();
  }
}
