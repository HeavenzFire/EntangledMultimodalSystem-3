/**
 * Seegool Privacy Guardian — ternary review gate.
 * Creator: Zachary Dakota Hulse
 * Worker: W13 — Seegool Privacy No Telemetry
 */

import type {
  PrivacyGateInput,
  PrivacyGateResult,
  PrivacyReview,
} from "./contracts.js";

export function evaluatePrivacyGate(input: PrivacyGateInput): PrivacyGateResult {
  const reasons: string[] = [];
  const declared = new Set(input.declaredFlowIds);
  const observed = new Set(input.observedFlowIds);
  const undeclared = [...observed].filter((id) => !declared.has(id));

  for (const id of undeclared) reasons.push(`Undeclared observed data flow: ${id}`);
  if (undeclared.length > 0) return { decision: "REJECT", reasons };

  for (const id of declared) {
    if (!observed.has(id)) reasons.push(`Declared data flow lacks runtime evidence: ${id}`);
  }

  const evidence = new Set(input.suppliedEvidence);
  for (const required of input.requiredEvidence) {
    if (!evidence.has(required)) reasons.push(`Missing required evidence: ${required}`);
  }

  const reviewsByReviewer = new Map<string, PrivacyReview[]>();
  for (const review of input.reviews) {
    const list = reviewsByReviewer.get(review.reviewerId) ?? [];
    list.push(review);
    reviewsByReviewer.set(review.reviewerId, list);
  }

  for (const reviewerId of input.requiredReviewerIds) {
    const reviews = reviewsByReviewer.get(reviewerId) ?? [];
    if (reviews.length !== 1) {
      reasons.push(`Reviewer ${reviewerId} must provide exactly one review`);
      continue;
    }
    const [review] = reviews;
    if (review.decision === "REJECT") {
      reasons.push(`Reviewer ${reviewerId} rejected: ${review.findings.join("; ") || "no finding supplied"}`);
    } else if (review.decision === "NEEDS_EVIDENCE") {
      reasons.push(`Reviewer ${reviewerId} requires evidence: ${review.findings.join("; ") || "unspecified"}`);
    }
    if (review.evidence.length === 0) {
      reasons.push(`Reviewer ${reviewerId} supplied no evidence references`);
    }
  }

  if (reasons.some((reason) => reason.includes(" rejected:"))) {
    return { decision: "REJECT", reasons };
  }
  if (reasons.length > 0) return { decision: "NEEDS_EVIDENCE", reasons };
  if (input.requiredReviewerIds.length === 0) {
    return {
      decision: "NEEDS_EVIDENCE",
      reasons: ["No independent reviewers configured; consensus cannot be established"],
    };
  }

  return { decision: "AFFIRM", reasons: ["All declared flows, required evidence, and independent reviews verified"] };
}
