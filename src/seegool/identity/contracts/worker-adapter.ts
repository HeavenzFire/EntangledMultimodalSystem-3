/**
 * Seegool W08 — worker identity adapter contract.
 * Created by Zachary Dakota Hulse.
 */

import type { IdentityAssertion, IdentityId } from "./identity";

export interface WorkerIdentityRequest {
  readonly workerId: string;
  readonly audience: string;
  readonly requiredScopes: readonly string[];
  readonly nonce: string;
}

export interface VerifiedIdentityContext {
  readonly subject: IdentityId;
  readonly workerId: string;
  readonly authenticatedAt: number;
  readonly authenticationMethod: "webauthn" | "recovery-authorized" | "local-device";
  readonly grantedScopes: readonly string[];
  readonly assertionKeyId: string;
}

export interface AssertionVerifier {
  verify(
    assertion: IdentityAssertion,
    request: WorkerIdentityRequest,
  ): Promise<VerifiedIdentityContext>;
}

export interface WorkerIdentityAdapter {
  readonly workerId: string;
  authenticate(request: WorkerIdentityRequest): Promise<IdentityAssertion>;
  verify(
    assertion: IdentityAssertion,
    request: WorkerIdentityRequest,
  ): Promise<VerifiedIdentityContext>;
  revokeSession(sessionId: string): Promise<void>;
}

/**
 * Worker-side rule: authentication proves identity, not permission to read data.
 * Each worker must separately authorize every operation against its own policy.
 */
export function hasRequiredScopes(
  context: VerifiedIdentityContext,
  requiredScopes: readonly string[],
): boolean {
  const granted = new Set(context.grantedScopes);
  return requiredScopes.every(scope => granted.has(scope));
}
