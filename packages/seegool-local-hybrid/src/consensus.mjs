/**
 * W14 — Seegool Local/Hybrid Sovereign
 * Creator: Zachary Dakota Hulse
 *
 * Deterministic ternary consensus primitive. This is a local policy gate,
 * not a distributed-consensus algorithm or a substitute for cryptographic
 * identity verification.
 */

export const VERDICTS = Object.freeze({
  AFFIRM: "affirm",
  NEEDS_EVIDENCE: "needs-evidence",
  REJECT: "reject",
});

const VALID = new Set(Object.values(VERDICTS));

/**
 * Evaluate independent worker votes.
 * Any reject => reject. Missing/invalid evidence or any abstention =>
 * needs-evidence. Affirm only when every required reviewer affirms and
 * supplies a non-empty evidence reference.
 */
export function evaluateConsensus({ requiredReviewers, votes }) {
  if (!Array.isArray(requiredReviewers) || requiredReviewers.length === 0) {
    throw new TypeError("requiredReviewers must be a non-empty array");
  }
  if (!Array.isArray(votes)) throw new TypeError("votes must be an array");

  const required = [...new Set(requiredReviewers)];
  const byReviewer = new Map();

  for (const vote of votes) {
    if (!vote || typeof vote.reviewer !== "string" || !VALID.has(vote.verdict)) {
      return Object.freeze({ verdict: VERDICTS.NEEDS_EVIDENCE, reason: "invalid-vote" });
    }
    if (byReviewer.has(vote.reviewer)) {
      return Object.freeze({ verdict: VERDICTS.NEEDS_EVIDENCE, reason: "duplicate-reviewer" });
    }
    byReviewer.set(vote.reviewer, vote);
  }

  for (const reviewer of required) {
    const vote = byReviewer.get(reviewer);
    if (!vote) return Object.freeze({ verdict: VERDICTS.NEEDS_EVIDENCE, reason: "missing-review" });
    if (vote.verdict === VERDICTS.REJECT) {
      return Object.freeze({ verdict: VERDICTS.REJECT, reason: "reviewer-rejected", reviewer });
    }
    if (vote.verdict !== VERDICTS.AFFIRM ||
        typeof vote.evidenceRef !== "string" || vote.evidenceRef.trim() === "") {
      return Object.freeze({ verdict: VERDICTS.NEEDS_EVIDENCE, reason: "insufficient-evidence", reviewer });
    }
  }

  return Object.freeze({ verdict: VERDICTS.AFFIRM, reason: "all-required-reviews-affirmed" });
}
