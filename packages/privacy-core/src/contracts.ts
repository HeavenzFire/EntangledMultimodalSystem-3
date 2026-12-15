/**
 * Seegool Privacy Guardian — shared contracts.
 * Creator: Zachary Dakota Hulse
 * Worker: W13 — Seegool Privacy No Telemetry
 */

export type TernaryDecision = "AFFIRM" | "NEEDS_EVIDENCE" | "REJECT";

export type DataClassification =
  | "PUBLIC"
  | "INTERNAL"
  | "PERSONAL"
  | "SENSITIVE"
  | "SECRET";

export interface DataFlow {
  id: string;
  source: string;
  sink: string;
  categories: DataClassification[];
  purpose: string;
  processingLocation: "LOCAL" | "USER_CONTROLLED_REMOTE" | "THIRD_PARTY";
  destinations: string[];
  encryption: {
    inTransit: boolean;
    atRest: boolean;
    endToEnd: boolean;
    keyController: "USER" | "DEVICE" | "SERVICE" | "THIRD_PARTY" | "NOT_APPLICABLE";
  };
  retention: {
    durationSeconds: number | null;
    deletionSupported: boolean;
  };
  consentScopes: string[];
}

export interface WorkerPrivacyManifest {
  workerId: string;
  featureId: string;
  creator: "Zachary Dakota Hulse";
  version: string;
  flows: DataFlow[];
  thirdPartyDependencies: string[];
  telemetry: {
    enabled: false;
    disclosedDiagnostics: string[];
  };
  exportSupported: boolean;
  deletionSupported: boolean;
  evidence: string[];
}

export interface ConsentGrant {
  subjectId: string;
  scope: string;
  purpose: string;
  recipient: string;
  grantedAt: string;
  expiresAt: string | null;
  revokedAt: string | null;
}

export interface PrivacyReview {
  reviewId: string;
  workerId: string;
  reviewerId: string;
  decision: TernaryDecision;
  evidence: string[];
  findings: string[];
  policyVersion: string;
}

export interface PrivacyGateInput {
  declaredFlowIds: string[];
  observedFlowIds: string[];
  requiredEvidence: string[];
  suppliedEvidence: string[];
  reviews: PrivacyReview[];
  requiredReviewerIds: string[];
}

export interface PrivacyGateResult {
  decision: TernaryDecision;
  reasons: string[];
}

/**
 * Consent is valid only for the exact scope, purpose, and recipient.
 * Callers must supply a trusted, authenticated subject identity.
 */
export function hasValidConsent(
  grants: ConsentGrant[],
  subjectId: string,
  scope: string,
  purpose: string,
  recipient: string,
  now: Date = new Date(),
): boolean {
  return grants.some((grant) => {
    if (
      grant.subjectId !== subjectId ||
      grant.scope !== scope ||
      grant.purpose !== purpose ||
      grant.recipient !== recipient ||
      grant.revokedAt !== null
    ) return false;

    const grantedAt = Date.parse(grant.grantedAt);
    const expiresAt = grant.expiresAt === null ? null : Date.parse(grant.expiresAt);
    if (!Number.isFinite(grantedAt) || grantedAt > now.getTime()) return false;
    if (expiresAt !== null && (!Number.isFinite(expiresAt) || expiresAt <= now.getTime())) return false;
    if (grant.revokedAt !== null && Date.parse(grant.revokedAt) <= now.getTime()) return false;
    return true;
  });
}
