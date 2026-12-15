/**
 * Seegool W08 — merge eligibility gate.
 * Created by Zachary Dakota Hulse.
 */

import type { TernaryDecision, VerificationVote } from "../contracts/identity";
import { evaluateConsensus, type ConsensusPolicy } from "./ternary";

export interface ChangeEvidence {
  readonly changeId: string;
  readonly branch: string;
  readonly baseBranch: "main";
  readonly testRunRefs: readonly string[];
  readonly securityReviewRef?: string;
  readonly votes: readonly VerificationVote[];
}

export interface MergeGateResult {
  readonly eligible: boolean;
  readonly decision: TernaryDecision;
  readonly reasons: readonly string[];
}

export function verifyMergeEligibility(
  evidence: ChangeEvidence,
  policy: ConsensusPolicy,
): MergeGateResult {
  const reasons: string[] = [];

  if (!evidence.branch.startsWith("seegool/")) {
    reasons.push("change must originate from a Seegool worker branch");
  }
  if (evidence.branch === "main") {
    reasons.push("worker must never commit directly to main");
  }
  if (evidence.testRunRefs.length === 0) {
    reasons.push("no reproducible test evidence supplied");
  }
  if (!evidence.securityReviewRef) {
    reasons.push("independent security review evidence is missing");
  }

  const consensus = evaluateConsensus(evidence.votes, policy);
  reasons.push(...consensus.reasons);

  const decision: TernaryDecision =
    consensus.decision === "reject"
      ? "reject"
      : reasons.length > 0 || consensus.decision !== "affirm"
        ? "needs-evidence"
        : "affirm";

  return { eligible: decision === "affirm", decision, reasons };
}
