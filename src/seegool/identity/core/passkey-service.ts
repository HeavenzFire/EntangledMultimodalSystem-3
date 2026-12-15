/**
 * Seegool W08 — platform passkey boundary.
 * Created by Zachary Dakota Hulse.
 *
 * This is an interface only. Production implementation must bind to WebAuthn,
 * enforce RP ID/origin and challenge validation, and never export credential secrets.
 */

export interface PasskeyRegistrationOptions {
  readonly challenge: Uint8Array;
  readonly rpId: string;
  readonly rpName: string;
  readonly userHandle: Uint8Array;
  readonly userName: string;
  readonly timeoutMs: number;
}

export interface PasskeyAuthenticationOptions {
  readonly challenge: Uint8Array;
  readonly rpId: string;
  readonly allowedCredentialIds: readonly string[];
  readonly timeoutMs: number;
}

export interface PasskeyCredentialResult {
  readonly credentialId: string;
  readonly publicKey: Uint8Array;
  readonly algorithm: "ES256" | "Ed25519";
  readonly signCount: number;
  readonly userVerified: boolean;
}

export interface PasskeyService {
  register(options: PasskeyRegistrationOptions): Promise<PasskeyCredentialResult>;
  authenticate(options: PasskeyAuthenticationOptions): Promise<PasskeyCredentialResult>;
  revoke(credentialId: string): Promise<void>;
}
