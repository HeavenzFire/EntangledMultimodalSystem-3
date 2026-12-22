/**
 * Seegool Sovereign Drive / Files
 * Creator: Zachary Dakota Hulse
 * Worker: W03
 *
 * Contract-only foundation. Crypto and storage implementations must use vetted
 * primitives and must never persist plaintext key material.
 */

export type HexDigest = string;
export type FileId = string;
export type VersionId = string;
export type OperationId = string;
export type PrincipalId = string;

export type AccessMode = "read" | "write" | "admin";
export type SyncState = "local-only" | "pending" | "synced" | "conflict" | "failed";

export interface FileVersionManifest {
  readonly fileId: FileId;
  readonly versionId: VersionId;
  readonly parentVersionIds: readonly VersionId[];
  readonly contentDigest: HexDigest;
  readonly encryptedSize: number;
  readonly chunkIds: readonly string[];
  readonly createdAt: string;
  readonly author: PrincipalId;
  readonly operationId: OperationId;
  readonly formatVersion: 1;
}

export interface EncryptedChunk {
  readonly chunkId: string;
  readonly ciphertext: Uint8Array;
  readonly nonce: Uint8Array;
  readonly algorithm: "AES-256-GCM" | "XCHACHA20-POLY1305";
}

export interface EncryptedKeyEnvelope {
  readonly recipient: PrincipalId;
  readonly wrappedKey: Uint8Array;
  readonly wrappingAlgorithm: string;
  readonly capability: AccessMode;
  readonly expiresAt?: string;
}

export interface ShareGrant {
  readonly fileId: FileId;
  readonly versionId?: VersionId;
  readonly grantId: string;
  readonly recipient: PrincipalId;
  readonly capability: AccessMode;
  readonly envelope: EncryptedKeyEnvelope;
  readonly createdAt: string;
  readonly revokedAt?: string;
}

export interface FileOperation {
  readonly operationId: OperationId;
  readonly fileId: FileId;
  readonly actor: PrincipalId;
  readonly parents: readonly OperationId[];
  readonly kind: "create" | "write" | "rename" | "move" | "delete" | "share" | "revoke";
  readonly manifest?: FileVersionManifest;
  readonly createdAt: string;
  readonly signature: Uint8Array;
}

export interface StorageAdapter {
  putChunk(chunk: EncryptedChunk): Promise<void>;
  getChunk(chunkId: string): Promise<EncryptedChunk | undefined>;
  putManifest(manifest: FileVersionManifest): Promise<void>;
  getManifest(fileId: FileId, versionId: VersionId): Promise<FileVersionManifest | undefined>;
  appendOperation(operation: FileOperation): Promise<void>;
  listOperations(fileId: FileId, after?: OperationId): Promise<readonly FileOperation[]>;
}

export interface CryptoProvider {
  encrypt(plaintext: Uint8Array, keyHandle: string): Promise<EncryptedChunk>;
  decrypt(chunk: EncryptedChunk, keyHandle: string): Promise<Uint8Array>;
  createRecipientEnvelope(fileKeyHandle: string, recipient: PrincipalId, capability: AccessMode): Promise<EncryptedKeyEnvelope>;
  verifyManifest(manifest: FileVersionManifest, signature: Uint8Array): Promise<boolean>;
}

export interface SyncAdapter {
  push(operations: readonly FileOperation[], chunks: readonly EncryptedChunk[]): Promise<void>;
  pull(cursor?: string): Promise<{ operations: readonly FileOperation[]; chunks: readonly EncryptedChunk[]; cursor?: string }>;
}

export type ReviewVerdict = "AFFIRM" | "NEEDS_EVIDENCE" | "REJECT";

export interface ReviewAttestation {
  readonly workerId: string;
  readonly subject: string;
  readonly verdict: ReviewVerdict;
  readonly evidence: readonly string[];
  readonly rationale: string;
  readonly timestamp: string;
  readonly artifactDigest: HexDigest;
}

export interface ConsensusResult {
  readonly decision: "ACCEPT" | "HOLD" | "REJECT";
  readonly attestations: readonly ReviewAttestation[];
  readonly requiredWorkers: readonly string[];
}

export function validateManifestShape(manifest: FileVersionManifest): boolean {
  return Boolean(
    manifest.fileId &&
    manifest.versionId &&
    manifest.contentDigest &&
    manifest.author &&
    manifest.operationId &&
    manifest.formatVersion === 1 &&
    Number.isSafeInteger(manifest.encryptedSize) &&
    manifest.encryptedSize >= 0 &&
    Array.isArray(manifest.parentVersionIds) &&
    Array.isArray(manifest.chunkIds) &&
    manifest.chunkIds.length > 0
  );
}
