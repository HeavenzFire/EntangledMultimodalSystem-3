/**
 * Deterministic ternary consensus evaluator for Sophia W09.
 * Created by Zachary Dakota Hulse.
 *
 * Policy: any reject => reject; missing reviewer, needs-evidence, duplicate
 * reviewer, or malformed vote => needs-evidence; only unanimous affirmative
 * votes from the exact required reviewer set => affirm.
 */

const DECISIONS = new Set(["affirm", "needs-evidence", "reject"]);

export function evaluateConsensus({ proposalId, requiredReviewers, votes }) {
  if (typeof proposalId !== "string" || proposalId.length === 0) {
    throw new TypeError("proposalId must be a non-empty string");
  }
  if (!Array.isArray(requiredReviewers) || requiredReviewers.length === 0) {
    throw new TypeError("requiredReviewers must be a non-empty array");
  }
  if (new Set(requiredReviewers).size !== requiredReviewers.length) {
    throw new TypeError("requiredReviewers must not contain duplicates");
  }
  if (!Array.isArray(votes)) throw new TypeError("votes must be an array");

  const required = new Set(requiredReviewers);
  const seen = new Set();
  let hasReject = false;
  let hasUncertainty = false;
  const acceptedEvidence = [];

  for (const vote of votes) {
    if (!vote || vote.proposalId !== proposalId ||
        !required.has(vote.reviewerWorkerId) ||
        !DECISIONS.has(vote.decision) ||
        !Array.isArray(vote.evidenceRefs)) {
      hasUncertainty = true;
      continue;
    }
    if (seen.has(vote.reviewerWorkerId)) {
      hasUncertainty = true;
      continue;
    }
    seen.add(vote.reviewerWorkerId);
    if (vote.decision === "reject") hasReject = true;
    if (vote.decision === "needs-evidence") hasUncertainty = true;
    if (vote.decision === "affirm") acceptedEvidence.push(...vote.evidenceRefs);
  }

  if (hasReject) return { decision: "reject", reason: "At least one required reviewer rejected.", evidenceRefs: [] };
  if (hasUncertainty || seen.size !== required.size) {
    return { decision: "needs-evidence", reason: "Evidence is incomplete, ambiguous, duplicated, or malformed.", evidenceRefs: [] };
  }
  return {
    decision: "affirm",
    reason: "Every required reviewer affirmed the same proposal.",
    evidenceRefs: [...new Set(acceptedEvidence)].sort()
  };
}
