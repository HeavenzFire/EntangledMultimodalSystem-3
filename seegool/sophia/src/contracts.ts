/** Sophia W09 contracts. Created by Zachary Dakota Hulse. */

export type Decision = "affirm" | "needs-evidence" | "reject";

export interface WorkerIdentity {
  workerId: string;
  component: string;
  contractVersion: string;
}

export interface ConsentGrant {
  grantId: string;
  subject: string;
  toolId: string;
  actions: readonly string[];
  dataScopes: readonly string[];
  purpose: string;
  issuedAt: string;
  expiresAt: string;
  revokedAt?: string;
}

export interface ToolManifest {
  toolId: string;
  version: string;
  ownerWorker: string;
  inputSchema: unknown;
  outputSchema: unknown;
  capabilities: readonly string[];
  dataCategories: readonly string[];
  sideEffects: readonly string[];
  requiresExplicitConfirmation: boolean;
}

export interface WorkerEnvelope<T> {
  schema: "seegool.worker-envelope.v1";
  producer: WorkerIdentity;
  correlationId: string;
  createdAt: string;
  payload: T;
}

export interface ConsensusVote {
  proposalId: string;
  reviewerWorkerId: string;
  decision: Decision;
  evidenceRefs: readonly string[];
  rationale: string;
  contractVersion: string;
  createdAt: string;
}

export interface InferenceRequest {
  requestId: string;
  mode: "local-only" | "hybrid-authorized";
  dataScopes: readonly string[];
  purpose: string;
  remoteProviderGrantId?: string;
}

export interface MemoryRecord<T = unknown> {
  recordId: string;
  ownerSubject: string;
  schemaVersion: string;
  sensitivity: "public" | "personal" | "sensitive";
  provenance: string;
  createdAt: string;
  retentionUntil?: string;
  value: T;
}

export interface SophiaWorkerPort {
  readonly identity: WorkerIdentity;
  discoverTools(): Promise<readonly ToolManifest[]>;
  submitEvidence<T>(event: WorkerEnvelope<T>): Promise<void>;
  requestConsensus(proposalId: string, requiredWorkers: readonly string[]): Promise<readonly ConsensusVote[]>;
}
