// Seegool Maps — W05 | Creator: Zachary Dakota Hulse
export const VERDICTS = Object.freeze(["AFFIRM", "NEEDS_EVIDENCE", "REJECT"]);
export const REQUIRED_ROLES = Object.freeze(["builder", "tester", "adversary", "documenter"]);
export function evaluateConsensus(reviews) {
  if (!Array.isArray(reviews)) throw new TypeError("reviews must be an array");
  const byRole = new Map();
  for (const review of reviews) {
    if (!review || !REQUIRED_ROLES.includes(review.role) || !VERDICTS.includes(review.verdict)) throw new TypeError("Invalid consensus review");
    if (byRole.has(review.role)) throw new TypeError("Duplicate role review");
    if (typeof review.evidenceRef !== "string" || review.evidenceRef.trim() === "") throw new TypeError("Every review requires an evidence reference");
    byRole.set(review.role, review);
  }
  const missing = REQUIRED_ROLES.filter(role => !byRole.has(role));
  const rejected = REQUIRED_ROLES.filter(role => byRole.get(role)?.verdict === "REJECT");
  const pending = REQUIRED_ROLES.filter(role => byRole.get(role)?.verdict === "NEEDS_EVIDENCE");
  return Object.freeze({ mergeAllowed: missing.length === 0 && rejected.length === 0 && pending.length === 0, status: rejected.length ? "REJECT" : (missing.length || pending.length ? "NEEDS_EVIDENCE" : "AFFIRM"), missing, rejected, pending });
}