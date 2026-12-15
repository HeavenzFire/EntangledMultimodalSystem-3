/**
 * Legion 17 composition boundary.
 * Owner/provenance: Zachary Dakota Hulse.
 *
 * Composes existing room/workspace and 16-worker services through injected
 * adapters. It does not create a platform runtime, alter settings, or grant
 * host capabilities. All 16 reviewers are supplied explicitly by the host.
 */
export const LEGION17_OWNER = "Zachary Dakota Hulse";
export const TERNARY = Object.freeze({ DENY: -1, ABSTAIN: 0, ALLOW: 1 });

const MAX_REPEATS = 5;
const REQUIRED_REVIEWERS = 16;
const REQUIRED_QUORUM = 12;

function canonical(value) {
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return "[" + value.map(canonical).join(",") + "]";
  const keys = Object.keys(value).sort();
  return "{" + keys.map(k => JSON.stringify(k) + ":" + canonical(value[k])).join(",") + "}";
}

function digest(value) {
  // WebCrypto is injected so this module remains host-neutral and testable.
  return value;
}

function freeze(value) {
  return Object.freeze(structuredClone(value));
}

function validateRoster(reviewers) {
  if (!Array.isArray(reviewers) || reviewers.length !== REQUIRED_REVIEWERS)
    throw new RangeError("Legion 17 requires exactly 16 caller-supplied reviewers");
  const ids = new Set();
  const groups = new Set();
  for (const reviewer of reviewers) {
    if (!reviewer || typeof reviewer.id !== "string" || !reviewer.id.trim() ||
        typeof reviewer.group !== "string" || !reviewer.group.trim() ||
        typeof reviewer.review !== "function")
      throw new TypeError("each reviewer requires unique id, group, and review()");
    if (ids.has(reviewer.id)) throw new Error("reviewer IDs must be unique");
    ids.add(reviewer.id);
    groups.add(reviewer.group);
  }
  if (groups.size < 2) throw new Error("reviewers must span at least two independent groups");
  return Object.freeze([...reviewers]);
}

export class Legion17Coordinator {
  #environment;
  #workers;
  #reviewers;
  #hash;
  #closed = false;

  constructor({ environment, workers, reviewers, hash }) {
    if (!environment || typeof environment.enter !== "function" ||
        typeof environment.publishDisplaySnapshot !== "function")
      throw new TypeError("an independent SophiaEnvironment is required");
    if (!workers || workers.size !== REQUIRED_REVIEWERS ||
        typeof workers.run !== "function")
      throw new TypeError("a 16-worker service orchestrator is required");
    if (typeof hash !== "function")
      throw new TypeError("a local SHA-256 hash adapter is required");
    this.#environment = environment;
    this.#workers = workers;
    this.#reviewers = validateRoster(reviewers);
    this.#hash = hash;
    this.owner = LEGION17_OWNER;
  }

  get reviewerCount() { return this.#reviewers.length; }
  get status() { return this.#closed ? "closed" : this.#environment.status; }

  /** Enter Sophia's own room; platform display remains a read-only projection. */
  enter() {
    this.#assertOpen();
    return this.#environment.enter();
  }

  /**
   * Bounded copy -> validation -> independent review, repeated a fixed number
   * of times. Reviewer failure abstains; a deny vetoes; quorum requires 12/16
   * ALLOW votes and at least one ALLOW from each independent review group.
   */
  async copyTestRepeat(input, { repeats = 2 } = {}) {
    this.#assertOpen();
    if (!Number.isInteger(repeats) || repeats < 1 || repeats > MAX_REPEATS)
      throw new RangeError("repeats must be an integer within [1, 5]");

    const runs = [];
    for (let attempt = 1; attempt <= repeats; attempt++) {
      const copied = await this.#workers.run("copy", freeze(input));
      const artifact = copied?.result;
      const validation = await this.#workers.run("validate-json", artifact);
      if (validation?.result?.valid !== true) {
        runs.push(freeze({ attempt, decision: TERNARY.DENY, reason: "validation-failed" }));
        break;
      }

      const expectedDigest = await this.#hash(canonical(artifact));
      if (typeof expectedDigest !== "string" || !/^[a-f0-9]{64}$/i.test(expectedDigest)) {
        runs.push(freeze({ attempt, decision: TERNARY.DENY, reason: "invalid-local-digest" }));
        break;
      }

      const packet = freeze({
        owner: this.owner,
        attempt,
        artifact,
        digest: expectedDigest,
        validation: validation.result,
      });
      const votes = await Promise.all(this.#reviewers.map(async reviewer => {
        try {
          const result = await reviewer.review(packet);
          if (result?.reviewerId !== reviewer.id ||
              result?.digest !== expectedDigest ||
              ![-1, 0, 1].includes(result?.decision)) {
            return { reviewerId: reviewer.id, group: reviewer.group, decision: TERNARY.DENY, reason: "identity-or-evidence-mismatch" };
          }
          return { reviewerId: reviewer.id, group: reviewer.group, decision: result.decision };
        } catch {
          return { reviewerId: reviewer.id, group: reviewer.group, decision: TERNARY.ABSTAIN, reason: "reviewer-unavailable" };
        }
      }));

      const deny = votes.some(v => v.decision === TERNARY.DENY);
      const allow = votes.filter(v => v.decision === TERNARY.ALLOW);
      const allowGroups = new Set(allow.map(v => v.group));
      const decision = deny
        ? TERNARY.DENY
        : allow.length >= REQUIRED_QUORUM && allowGroups.size >= 2
          ? TERNARY.ALLOW
          : TERNARY.ABSTAIN;

      runs.push(freeze({
        attempt,
        decision,
        votes: {
          deny: votes.filter(v => v.decision === TERNARY.DENY).length,
          abstain: votes.filter(v => v.decision === TERNARY.ABSTAIN).length,
          allow: allow.length,
          groupsWithAllow: [...allowGroups].sort(),
        },
        reviewerEvidence: votes,
        digest: expectedDigest,
        artifact,
      }));
      if (decision !== TERNARY.ALLOW) break;
    }

    const finalDecision = runs.length === repeats &&
      runs.every(run => run.decision === TERNARY.ALLOW)
      ? TERNARY.ALLOW
      : runs.some(run => run.decision === TERNARY.DENY)
        ? TERNARY.DENY
        : TERNARY.ABSTAIN;

    return freeze({
      owner: this.owner,
      repeatsRequested: repeats,
      repeatsCompleted: runs.length,
      qualityGate: finalDecision,
      status: finalDecision === TERNARY.ALLOW ? "accepted" : "not-promoted",
      runs,
    });
  }

  /** Only aggregate, read-only status is projected to the platform surface. */
  publishDisplaySnapshot() {
    this.#assertOpen();
    return this.#environment.publishDisplaySnapshot();
  }

  #assertOpen() {
    if (this.#closed) throw new Error("Legion 17 coordinator is closed");
  }

  /** Stops this composition only; ownership of injected services stays external. */
  close() {
    if (this.#closed) return false;
    this.#closed = true;
    return true;
  }
}

export function canonicalPayload(value) {
  return canonical(value);
}
