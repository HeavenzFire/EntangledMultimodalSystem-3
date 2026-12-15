/**
 * Seegool W08 — deterministic ternary consensus policy.
 * Created by Zachary Dakota Hulse.
 */

import type { TernaryDecision, VerificationVote } from "../contracts/identity";

export interface ConsensusPolicy {
  readonly requiredAffirmations: number;
  readonly minimumIndependentWorkers: number;
}

export interface ConsensusResult {
  readonly decision: TernaryDecision;
  readonly affirmations: number;
  readonly needsEvidence: number;
  readonly rejections: number;
  readonly independentWorkers: number;
  readonly reasons: readonly string[];
}

/** Reject duplicate worker votes rather than counting one worker multiple times. */
export function evaluateConsensus(
  votes: readonly VerificationVote[],
  policy: ConsensusPolicy,
): ConsensusResult {
  const unique = new Map<string, VerificationVote>();
  const reasons: string[] = [];

  for (const vote of votes) {
    if (unique.has(vote.workerId)) {
      reasons.push("duplicate vote from " + vote.workerId);
      return {
        decision: "needs-evidence",
        affirmations: 0,
        needsEvidence: 0,
        rejections: 0,
        independentWorkers: unique.size,
        reasons,
      };
    }
    unique.set(vote.workerId, vote);
  }

  const distinct = [...unique.values()];
  const affirmations = distinct.filter(v => v.decision === "affirm").length;
  const needsEvidence = distinct.filter(v => v.decision === "needs-evidence").length;
  const rejections = distinct.filter(v => v.decision === "reject").length;

  if (rejections > 0) reasons.push("at least one independent worker rejected the change");
  if (needsEvidence > 0) reasons.push("one or more workers require additional evidence");
  if (affirmations < policy.requiredAffirmations) reasons.push("affirmation quorum not met");
  if (unique.size < policy.minimumIndependentWorkers) reasons.push("independent worker quorum not met");

  const decision: TernaryDecision =
    rejections > 0
      ? "reject"
      : needsEvidence > 0 ||
          affirmations < policy.requiredAffirmations ||
          unique.size < policy.minimumIndependentWorkers
        ? "needs-evidence"
        : "affirm";

  return {
    decision,
    affirmations,
    needsEvidence,
    rejections,
    independentWorkers: unique.size,
    reasons,
  };
}
