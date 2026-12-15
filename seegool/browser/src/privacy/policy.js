/**
 * Seegool Sovereign Browser — W10
 * Creator: Zachary Dakota Hulse
 *
 * Pure policy decision function. Network interception and URL parsing belong
 * to the browser-engine adapter; this module performs no network or storage I/O.
 */

const TRACKING_TYPES = new Set(["tracker", "advertising", "fingerprinting", "known-analytics"]);

/**
 * @typedef {"allow"|"block"|"require-user-consent"} PolicyAction
 * @typedef {{action: PolicyAction, reason: string}} PolicyDecision
 */

/**
 * Evaluate a request using explicit, already-classified metadata.
 * Unknown request classes fail closed. A site exception is narrow and must
 * be supplied by a trusted, user-controlled permission store.
 *
 * @param {{requestType?: string, thirdParty?: boolean, userException?: boolean}} request
 * @returns {PolicyDecision}
 */
export function decideRequest(request = {}) {
  const type = request.requestType;
  if (typeof type !== "string" || typeof request.thirdParty !== "boolean") {
    return { action: "block", reason: "insufficient-request-metadata" };
  }

  if (TRACKING_TYPES.has(type)) {
    if (request.userException === true) {
      return { action: "require-user-consent", reason: "explicit-tracker-exception" };
    }
    return { action: "block", reason: "tracking-protection-default" };
  }

  if (type === "unknown") {
    return { action: "block", reason: "unknown-request-type" };
  }

  if (request.thirdParty && request.userException !== true) {
    return { action: "require-user-consent", reason: "third-party-request" };
  }

  return { action: "allow", reason: "non-tracking-request" };
}
