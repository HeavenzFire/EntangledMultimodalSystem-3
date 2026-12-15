/**
 * Seegool Sovereign Browser — W10
 * Creator: Zachary Dakota Hulse
 *
 * Consensus evaluation is deliberately pure. It does not publish to a ledger
 * or imply that any external worker has reviewed a change.
 */

export const DECISIONS = Object.freeze({
  AFFIRM: 1,
  NEEDS_EVIDENCE: 0,
  REJECT: -1
});

/**
 * Evaluate independent review records. Self-review is not accepted.
 * Every required reviewer must provide an AFFIRM for the exact commit.
 *
 * @param {{commit: string, author: string, requiredReviewers: string[], reviews: Array<{reviewer:string,commit:string,decision:number,evidence:string}>}} input
 * @returns {{accepted:boolean, reason:string}}
 */
export function evaluateConsensus(input) {
  if (!input || typeof input.commit !== "string" || !input.commit ||
      typeof input.author !== "string" || !Array.isArray(input.requiredReviewers) ||
      !Array.isArray(input.reviews)) {
    return { accepted: false, reason: "invalid-input" };
  }

  const required = [...new Set(input.requiredReviewers)];
  if (required.length === 0) return { accepted: false, reason: "no-independent-reviewers" };

  for (const reviewer of required) {
    if (reviewer === input.author) return { accepted: false, reason: "author-cannot-review-own-change" };
    const matching = input.reviews.filter(r => r.reviewer === reviewer && r.commit === input.commit);
    if (matching.length !== 1) return { accepted: false, reason: "missing-or-duplicate-review" };
    const review = matching[0];
    if (![-1, 0, 1].includes(review.decision) || typeof review.evidence !== "string" || !review.evidence.trim()) {
      return { accepted: false, reason: "invalid-or-missing-evidence" };
    }
    if (review.decision === -1) return { accepted: false, reason: "review-rejected" };
    if (review.decision === 0) return { accepted: false, reason: "evidence-required" };
  }

  return { accepted: true, reason: "all-required-independent-reviews-affirmed" };
}
