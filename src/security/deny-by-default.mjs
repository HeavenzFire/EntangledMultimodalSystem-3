import { randomUUID } from "node:crypto";

export const SecurityDecision = Object.freeze({
  DENY: -1,
  ABSTAIN: 0,
  ALLOW: 1,
});

const text = (value, max = 256) =>
  typeof value === "string" && value.trim().length > 0 && value.length <= max;
const uuid = value =>
  typeof value === "string" &&
  /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(value);

const exactMatch = (ruleValue, value) =>
  typeof ruleValue === "string" ? ruleValue === value :
  Array.isArray(ruleValue) ? ruleValue.includes(value) : false;

const matches = (rule, request, principalId) =>
  exactMatch(rule.action, request.action) &&
  exactMatch(rule.resource, request.resource) &&
  exactMatch(rule.purpose, request.purpose) &&
  (rule.principalIds === undefined || exactMatch(rule.principalIds, principalId));

function bounded(promise, timeoutMs, label) {
  let timer;
  return Promise.race([
    Promise.resolve(promise),
    new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error(label + " timed out")), timeoutMs);
    }),
  ]).finally(() => clearTimeout(timer));
}

/**
 * Authorization boundary for privileged Unified Field operations.
 *
 * authenticate() and verifyCapability() must be backed by trusted host
 * implementations (e.g. OS/process identity and signature verification).
 * This module deliberately does not treat caller-supplied identity fields
 * or unsigned capability objects as proof.
 */
export class DenyByDefaultSecurity {
  #logicalClock = 0;
  #appendTail = Promise.resolve();

  constructor({
    authenticate,
    verifyCapability,
    isRevoked,
    appendEvent,
    allowRules = [],
    denyRules = [],
    issuer,
    audience,
    nodeId = "uf-11-security",
    instanceId = "uf-11",
    version = "1.0.0",
    timeoutMs = 1000,
    now = () => Date.now(),
  }) {
    for (const [name, fn] of Object.entries({
      authenticate, verifyCapability, isRevoked, appendEvent, now,
    })) {
      if (typeof fn !== "function") throw new TypeError(name + " must be a trusted function");
    }
    if (!Array.isArray(allowRules) || !Array.isArray(denyRules)) {
      throw new TypeError("allowRules and denyRules must be arrays");
    }
    if (!text(issuer) || !text(audience) || !text(nodeId) || !text(instanceId) ||
        !Number.isInteger(timeoutMs) || timeoutMs < 1 || timeoutMs > 10000) {
      throw new TypeError("invalid security boundary configuration");
    }
    this.authenticate = authenticate;
    this.verifyCapability = verifyCapability;
    this.isRevoked = isRevoked;
    this.appendEvent = appendEvent;
    this.allowRules = Object.freeze(allowRules.map(rule => Object.freeze({ ...rule })));
    this.denyRules = Object.freeze(denyRules.map(rule => Object.freeze({ ...rule })));
    this.issuer = issuer;
    this.audience = audience;
    this.nodeId = nodeId;
    this.instanceId = instanceId;
    this.version = version;
    this.timeoutMs = timeoutMs;
    this.now = now;
  }

  async #record(request, decision, reason, principalId = null, capabilityId = null) {
    const prior = this.#appendTail;
    let release;
    this.#appendTail = new Promise(resolve => { release = resolve; });
    try {
      await bounded(prior, this.timeoutMs, "security evidence queue");
    } catch (error) {
      // Keep later writes blocked until the prior append actually settles.
      prior.then(() => release(), () => release());
      throw error;
    }
    let appendStarted = false;
    try {
      const logicalCounter = ++this.#logicalClock;
      const decisionName = decision === SecurityDecision.ALLOW ? "ALLOW" :
        decision === SecurityDecision.DENY ? "DENY" : "ABSTAIN";
      // The UF-02 MemoryLedger adapter persists this record and returns its
      // canonical heavenzfire.event.v1 memory.recorded envelope.
      const ledgerRecord = {
        schema: "heavenzfire.event.v1",
        producer: "uf-11-security",
        subject_ref: principalId ?? "system:uf-11-security",
        memory_type: "security.authorization",
        occurred_at: new Date(this.now()).toISOString(),
        payload: {
          decision: decisionName,
          reason,
          action: request.action ?? null,
          resource: request.resource ?? null,
          purpose: request.purpose ?? null,
          principal_id: principalId,
          capability_id: capabilityId,
          session_id: request.sessionId,
          correlation_id: request.correlationId,
          logical_clock: { node_id: this.nodeId, counter: logicalCounter },
        },
      };
      const append = Promise.resolve().then(() => this.appendEvent(ledgerRecord));
      appendStarted = true;
      append.then(() => release(), () => release());
      const event = await bounded(append, this.timeoutMs, "security evidence append");
      if (!event || event.schema !== "heavenzfire.event.v1" ||
          event.event_type !== "memory.recorded" || !uuid(event.event_id) ||
          !text(event.producer) || !text(event.subject_ref) ||
          !Number.isFinite(Date.parse(event.occurred_at)) ||
          !event.data || !uuid(event.data.entry_id) ||
          event.data.memory_type !== "security.authorization" ||
          !Number.isInteger(event.data.sequence) || event.data.sequence < 1 ||
          !/^[0-9a-f]{64}$/.test(event.data.previous_hash ?? "") ||
          !/^[0-9a-f]{64}$/.test(event.data.entry_hash ?? "") ||
          event.data.payload?.decision !== decisionName) {
        throw new Error("shared ledger returned an invalid heavenzfire.event.v1 envelope");
      }
      return event;
    } finally {
      if (!appendStarted) release();
    }
  }

  async authorize(input = {}) {
    const request = {
      requestId: text(input.requestId, 128) ? input.requestId : randomUUID(),
      sessionId: uuid(input.sessionId) ? input.sessionId : randomUUID(),
      correlationId: uuid(input.correlationId) ? input.correlationId : randomUUID(),
      action: input.action,
      resource: input.resource,
      purpose: input.purpose,
    };

    let decision = SecurityDecision.DENY;
    let reason = "invalid-request";
    let principalId = null;
    let capabilityId = null;

    if (!text(request.action, 128) || !text(request.resource, 512) ||
        !text(request.purpose, 256)) {
      return this.#finish(request, decision, reason, principalId, capabilityId);
    }

    try {
      const principal = await bounded(
        this.authenticate(input.credential),
        this.timeoutMs,
        "principal authentication",
      );
      if (!principal || principal.authenticated !== true || !text(principal.id, 256)) {
        reason = "principal-unauthenticated";
        return await this.#finish(request, decision, reason, principalId, capabilityId);
      }
      principalId = principal.id;

      const claims = await bounded(
        this.verifyCapability(input.capabilityToken),
        this.timeoutMs,
        "capability verification",
      );
      const nowSeconds = Math.floor(this.now() / 1000);
      if (!claims || claims.iss !== this.issuer || claims.aud !== this.audience ||
          claims.sub !== principalId || !text(claims.jti, 256) ||
          !Number.isInteger(claims.exp) || claims.exp <= nowSeconds ||
          (claims.nbf !== undefined && (!Number.isInteger(claims.nbf) || claims.nbf > nowSeconds)) ||
          !Array.isArray(claims.actions) || !Array.isArray(claims.resources) ||
          !Array.isArray(claims.purposes)) {
        reason = "capability-invalid-or-out-of-scope";
        return await this.#finish(request, decision, reason, principalId, capabilityId);
      }
      capabilityId = claims.jti;

      if (await bounded(this.isRevoked(claims.jti), this.timeoutMs, "revocation check")) {
        reason = "capability-revoked";
        return await this.#finish(request, decision, reason, principalId, capabilityId);
      }

      const capabilityMatches =
        claims.actions.includes(request.action) &&
        claims.resources.includes(request.resource) &&
        claims.purposes.includes(request.purpose);
      if (!capabilityMatches) {
        reason = "capability-scope-mismatch";
        return await this.#finish(request, decision, reason, principalId, capabilityId);
      }

      if (this.denyRules.some(rule => matches(rule, request, principalId))) {
        decision = SecurityDecision.DENY;
        reason = "explicit-policy-deny";
      } else if (this.allowRules.some(rule => matches(rule, request, principalId))) {
        decision = SecurityDecision.ALLOW;
        reason = "explicit-policy-allow";
      } else {
        decision = SecurityDecision.ABSTAIN;
        reason = "no-matching-allow-rule";
      }
      return await this.#finish(request, decision, reason, principalId, capabilityId);
    } catch (error) {
      reason = error?.message?.includes("timed out") ? "security-check-timeout" :
        "security-check-failed";
      return await this.#finish(request, SecurityDecision.DENY, reason, principalId, capabilityId);
    }
  }

  async #finish(request, decision, reason, principalId, capabilityId) {
    try {
      const event = await this.#record(request, decision, reason, principalId, capabilityId);
      return Object.freeze({
        decision,
        allowed: decision === SecurityDecision.ALLOW,
        reason,
        principalId,
        evidenceRecorded: true,
        eventId: event.event_id,
        sequence: event.data.sequence,
        event,
      });
    } catch {
      // No authorization is released unless the canonical evidence append succeeds.
      return Object.freeze({
        decision: SecurityDecision.DENY,
        allowed: false,
        reason: "security-evidence-unavailable",
        principalId,
        evidenceRecorded: false,
        eventId: null,
        sequence: null,
      });
    }
  }
}
