/**
 * Seegool W08 — Sovereign Identity contracts.
 * Created by Zachary Dakota Hulse.
 * No private key material is represented in these wire contracts.
 */

export type IdentityId = string;
export type DeviceId = string;
export type KeyId = string;
export type SessionId = string;
export type UnixSeconds = number;

export type AuthenticationMethod = "webauthn" | "recovery-authorized" | "local-device";

export interface PublicKeyDescriptor {
  readonly keyId: KeyId;
  readonly algorithm: "Ed25519" | "ES256";
  readonly publicKeyJwk: Readonly<Record<string, string>>;
  readonly createdAt: UnixSeconds;
  readonly revokedAt?: UnixSeconds;
}

export interface DeviceRecord {
  readonly deviceId: DeviceId;
  readonly label: string;
  readonly enrolledAt: UnixSeconds;
  readonly lastAuthenticatedAt?: UnixSeconds;
  readonly revokedAt?: UnixSeconds;
  readonly credentialId: string;
}

export interface IdentityProfile {
  readonly subject: IdentityId;
  readonly createdAt: UnixSeconds;
  readonly devices: readonly DeviceRecord[];
  readonly publicKeys: readonly PublicKeyDescriptor[];
}

export interface IdentityAssertion {
  readonly version: 1;
  readonly issuer: string;
  readonly subject: IdentityId;
  readonly audience: string;
  readonly issuedAt: UnixSeconds;
  readonly expiresAt: UnixSeconds;
  readonly keyId: KeyId;
  readonly authenticationMethod: AuthenticationMethod;
  readonly scopes: readonly string[];
  readonly nonce: string;
  readonly signature: string;
}

export interface SessionGrant {
  readonly sessionId: SessionId;
  readonly subject: IdentityId;
  readonly audience: string;
  readonly scopes: readonly string[];
  readonly createdAt: UnixSeconds;
  readonly expiresAt: UnixSeconds;
  readonly deviceId: DeviceId;
}

export interface RecoveryPolicy {
  readonly threshold: number;
  readonly participantCount: number;
  readonly minimumIndependentDevices: number;
  readonly coolingOffSeconds: number;
  readonly requiresUserConfirmation: true;
}

export interface RecoveryApproval {
  readonly recoveryId: string;
  readonly participantId: string;
  readonly approvedAt: UnixSeconds;
  readonly proofReference: string;
}

export type TernaryDecision = "affirm" | "needs-evidence" | "reject";

export interface VerificationVote {
  readonly workerId: string;
  readonly decision: TernaryDecision;
  readonly evidenceRefs: readonly string[];
  readonly reason: string;
  readonly policyVersion: string;
}

export interface IdentityEvent {
  readonly schema: "heavenzfire.event.v1";
  readonly eventId: string;
  readonly worker: "W08";
  readonly actor: IdentityId | "system";
  readonly eventType:
    | "identity.created"
    | "device.enrolled"
    | "device.revoked"
    | "session.issued"
    | "session.revoked"
    | "recovery.started"
    | "recovery.completed"
    | "recovery.rejected";
  readonly occurredAt: UnixSeconds;
  readonly evidenceRefs: readonly string[];
}
