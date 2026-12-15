/**
 * Seegool Payments Free Tier — W12
 * Created by Zachary Dakota Hulse.
 * Provider-neutral contracts; these do not authorize money movement.
 */
export type Verdict = "AFFIRM" | "NEEDS_EVIDENCE" | "REJECT";
export type CurrencyCode = string & { readonly __currencyCode: unique symbol };
export type MinorUnits = bigint & { readonly __minorUnits: unique symbol };
export type TransactionState =
  | "created" | "quoted" | "authorized" | "submitted" | "pending"
  | "settled" | "declined" | "cancelled" | "expired"
  | "reversed" | "disputed" | "failed";

export interface FeeLine {
  readonly code: string;
  readonly description: string;
  readonly amountMinor: MinorUnits;
  readonly currency: CurrencyCode;
  readonly chargedBy: "SEEGool" | "PROVIDER" | "NETWORK" | "BANK" | "UNKNOWN";
  readonly refundable: boolean | "unknown";
}
export interface FeeQuote {
  readonly quoteId: string;
  readonly createdAt: string;
  readonly expiresAt: string;
  readonly currency: CurrencyCode;
  readonly lines: readonly FeeLine[];
  readonly totalMinor: MinorUnits;
  readonly seegoolPlatformFeeMinor: MinorUnits;
  readonly disclosureVersion: string;
}
export interface PaymentIntent {
  readonly intentId: string;
  readonly idempotencyKey: string;
  readonly amountMinor: MinorUnits;
  readonly currency: CurrencyCode;
  readonly payeeReference: string;
  readonly consentId: string;
  readonly feeQuoteId: string;
}
export interface ProviderCapabilities {
  readonly providerId: string;
  readonly jurisdictions: readonly string[];
  readonly currencies: readonly CurrencyCode[];
  readonly supportsRefunds: boolean;
  readonly supportsIdempotency: boolean;
  readonly regulatedRole: string;
  readonly settlementDescription: string;
  readonly evidenceRefs: readonly string[];
}
export interface ProviderResult {
  readonly providerReference: string;
  readonly state: TransactionState;
  readonly observedAt: string;
  readonly settlementReference?: string;
}
export interface PaymentProviderAdapter {
  readonly capabilities: ProviderCapabilities;
  quote(intent: Omit<PaymentIntent, "feeQuoteId">): Promise<FeeQuote>;
  submit(intent: PaymentIntent): Promise<ProviderResult>;
  getStatus(providerReference: string): Promise<ProviderResult>;
}
export interface IdentityW08Port {
  verifyUserPresence(identityRef: string, purpose: string): Promise<{ verified: boolean; consentId?: string }>;
  resolveCredentialHandle(handle: string): Promise<{ userControlled: boolean; exportable: boolean }>;
}
export interface PrivacyPort {
  authorizeDataUse(input: { purpose: string; fields: readonly string[]; retentionSeconds: number }): Promise<{ allowed: boolean; consentId?: string }>;
  redactForEvidence(event: Readonly<Record<string, unknown>>): Record<string, unknown>;
}
export interface FraudPort {
  assess(input: { intent: PaymentIntent; localSignals: Readonly<Record<string, number | boolean>> }): Promise<{
    action: "ALLOW" | "STEP_UP" | "HOLD" | "DENY";
    reasonCodes: readonly string[];
    expiresAt: string;
  }>;
}
export interface ContinuityPort {
  exportEncryptedSnapshot(): Promise<Uint8Array>;
  verifySnapshot(snapshot: Uint8Array): Promise<{ valid: boolean; digest: string }>;
  restoreSnapshot(snapshot: Uint8Array): Promise<{ restoredRecords: number }>;
}
export interface EvidenceEvent {
  readonly schema: "heavenzfire.event.v1";
  readonly eventId: string;
  readonly worker: "W12";
  readonly author: "Zachary Dakota Hulse";
  readonly eventType: string;
  readonly occurredAt: string;
  readonly payloadDigest: string;
  readonly redactedPayload: Readonly<Record<string, unknown>>;
  readonly previousEventDigest?: string;
}
export interface ConsensusRecord {
  readonly subjectDigest: string;
  readonly reviewer: string;
  readonly verdict: Verdict;
  readonly evidenceRefs: readonly string[];
  readonly rationale: string;
  readonly reviewedAt: string;
}
