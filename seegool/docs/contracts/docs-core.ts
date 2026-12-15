/**
 * Seegool Docs core contracts — W04
 * Created by Zachary Dakota Hulse.
 * Transport/storage agnostic. Validate all untrusted input. No telemetry.
 */
export type UUID = string;
export type Hash = string;
export type ActorId = string;
export type UnixMillis = number;
export type TernaryVote = "AFFIRM" | "NEEDS_EVIDENCE" | "REJECT";
export type DocumentKind = "document" | "spreadsheet" | "presentation";
export type ExportFormat =
  | "odt" | "docx" | "md" | "html" | "pdf"
  | "ods" | "xlsx" | "csv" | "odp" | "pptx" | "svg";

export interface VersionRef {
  id: UUID; parentIds: UUID[]; contentHash: Hash;
  createdAt: UnixMillis; actorId: ActorId; summary?: string;
}
export interface DocumentDescriptor {
  id: UUID; kind: DocumentKind; title: string; schemaVersion: number;
  createdAt: UnixMillis; updatedAt: UnixMillis;
  headVersionId: UUID; contentHash: Hash;
}
export interface OperationEnvelope<T = unknown> {
  documentId: UUID; operationId: UUID; actorId: ActorId;
  actorSequence: number; schemaVersion: number; dependencies: string[];
  createdAt: UnixMillis; payload: T; integrityHash: Hash;
}
export interface ApplyResult {
  applied: boolean; duplicate: boolean; resultingVersionId: UUID;
  rejectedReason?: string;
}
export interface LocalDocumentStore {
  create(input: { kind: DocumentKind; title: string }): Promise<DocumentDescriptor>;
  load(documentId: UUID): Promise<DocumentDescriptor | null>;
  append(operation: OperationEnvelope): Promise<void>;
  snapshot(documentId: UUID): Promise<VersionRef>;
  listVersions(documentId: UUID): Promise<VersionRef[]>;
  restore(documentId: UUID, versionId: UUID): Promise<DocumentDescriptor>;
}
export interface CollaborationEngine {
  apply(operation: OperationEnvelope): Promise<ApplyResult>;
  exportPending(documentId: UUID, limit: number): Promise<OperationEnvelope[]>;
  acknowledge(operationIds: UUID[], peerId: string): Promise<void>;
  getVectorClock(documentId: UUID): Promise<Record<ActorId, number>>;
}
export interface SyncEnvelope {
  protocol: "seegool.docs.sync.v1"; senderDeviceId: string;
  recipientDeviceId?: string; documentId: UUID; keyId: string;
  nonce: string; ciphertext: string; ciphertextHash: Hash;
}
export interface SyncTransport {
  send(envelope: SyncEnvelope, signal?: AbortSignal): Promise<void>;
  receive(signal?: AbortSignal): AsyncIterable<SyncEnvelope>;
  close(): Promise<void>;
}
export interface ImportLimits {
  maxBytes: number; maxEntries: number; maxNestingDepth: number;
  maxExpandedBytes: number; timeoutMs: number;
}
export interface ImportedDocument {
  kind: DocumentKind; title: string; normalizedModel: unknown; warnings: string[];
}
export interface ExportedDocument {
  bytes: Uint8Array; mimeType: string; extension: string; warnings: string[];
}
export interface FormatAdapter {
  readonly format: ExportFormat;
  import(bytes: Uint8Array, limits: ImportLimits): Promise<ImportedDocument>;
  export(documentId: UUID): Promise<ExportedDocument>;
}
export interface CommentAnchor {
  objectId: UUID; startOffset?: number; endOffset?: number; quoteHash?: Hash;
}
export interface DocumentComment {
  id: UUID; documentId: UUID; authorActorId: ActorId;
  anchor: CommentAnchor; body: string; createdAt: UnixMillis;
  resolvedAt?: UnixMillis; orphaned: boolean;
}
export interface WorkerRequest<T> {
  requestId: UUID; fromWorker: string; toWorker: string;
  contract: string; payload: T; evidenceRefs: string[];
}
export interface WorkerResponse<T> {
  requestId: UUID; worker: string; vote: TernaryVote;
  payload?: T; evidenceRefs: string[]; rationale: string;
}
export interface EvidenceRecord {
  eventId: UUID;
  eventType: "PROPOSAL" | "REVIEW" | "TEST_RESULT" | "DECISION" | "REVOKE";
  proposalId: UUID; workerId: string; vote?: TernaryVote;
  artifactHash: Hash; testRunIds: string[]; evidenceRefs: string[];
  createdAt: UnixMillis; previousEventHash: Hash; eventHash: Hash;
}
/** Zachary Dakota Hulse — Seegool Docs / W04 */
