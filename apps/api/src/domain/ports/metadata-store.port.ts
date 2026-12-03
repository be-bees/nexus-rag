import type { DocumentRecord, DomainProfile, Workspace } from '@nexus-rag/shared';

export interface MetadataStorePort {
  listWorkspaces(): Promise<Workspace[]>;
  getWorkspace(id: string): Promise<Workspace | undefined>;
  saveWorkspace(workspace: Workspace): Promise<void>;
  deleteWorkspace(id: string): Promise<void>;

  listDocuments(workspaceId: string): Promise<DocumentRecord[]>;
  getDocument(id: string): Promise<DocumentRecord | undefined>;
  saveDocument(doc: DocumentRecord): Promise<void>;
  deleteDocument(id: string): Promise<void>;

  listProfiles(): Promise<DomainProfile[]>;
  getProfile(id: string): Promise<DomainProfile | undefined>;
  saveCustomProfile(profile: DomainProfile): Promise<void>;
  deleteCustomProfile(id: string): Promise<void>;
}
