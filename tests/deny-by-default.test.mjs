import test from "node:test";
import assert from "node:assert/strict";
import { createHash, randomUUID } from "node:crypto";
import { DenyByDefaultSecurity, SecurityDecision } from "../src/security/deny-by-default.mjs";

const SESSION = "11111111-1111-4111-8111-111111111111";
const CORRELATION = "22222222-2222-4222-8222-222222222222";
const claims = (overrides = {}) => ({
  iss: "heavenzfire.local",
  aud: "unified-field",
  sub: "principal:trusted-process",
  jti: "capability:camera-read:001",
  exp: 2_000_000_000,
  actions: ["camera.read"],
  resources: ["device:camera:0"],
  purposes: ["user-consented-preview"],
  ...overrides,
});
function fixture(overrides = {}) {
  const events = [];
  const security = new DenyByDefaultSecurity({
    issuer: "heavenzfire.local",
    audience: "unified-field",
    now: () => 1_900_000_000_000,
    authenticate: async () => ({ authenticated: true, id: "principal:trusted-process" }),
    verifyCapability: async token => token === "signed-capability" ? claims() : null,
    isRevoked: async () => false,
    appendEvent: async record => {
      const sequence = events.length + 1;
      const previousHash = events.at(-1)?.data.entry_hash ?? "0".repeat(64);
      const entryHash = createHash("sha256").update(JSON.stringify({ sequence, previousHash, record })).digest("hex");
      const event = {
        schema: "heavenzfire.event.v1", event_id: randomUUID(), event_type: "memory.recorded",
        occurred_at: record.occurred_at, producer: record.producer, subject_ref: record.subject_ref,
        data: { entry_id: randomUUID(), sequence, memory_type: record.memory_type, payload: record.payload,
          previous_hash: previousHash, entry_hash: entryHash },
      };
      events.push(event);
      return event;
    },
    allowRules: [{ action: "camera.read", resource: "device:camera:0", purpose: "user-consented-preview" }],
    ...overrides,
  });
  return { security, events };
}
const request = {
  credential: "host-bound-credential",
  capabilityToken: "signed-capability",
  action: "camera.read",
  resource: "device:camera:0",
  purpose: "user-consented-preview",
  sessionId: SESSION,
  correlationId: CORRELATION,
};

test("explicit matching capability and allow rule produce ALLOW with canonical event", async () => {
  const { security, events } = fixture();
  const result = await security.authorize(request);
  assert.equal(result.decision, SecurityDecision.ALLOW);
  assert.equal(result.allowed, true);
  assert.equal(result.evidenceRecorded, true);
  assert.equal(events.length, 1);
  assert.equal(events[0].schema, "heavenzfire.event.v1");
  assert.equal(events[0].event_type, "memory.recorded");
  assert.equal(events[0].data.memory_type, "security.authorization");
  assert.equal(events[0].data.payload.decision, "ALLOW");
  assert.equal(events[0].data.sequence, 1);
  assert.equal(events[0].data.payload.logical_clock.counter, 1);
  assert.equal(events[0].data.payload.session_id, SESSION);
  assert.equal(events[0].data.payload.correlation_id, CORRELATION);
});

test("no matching allow rule is ABSTAIN and never ALLOW", async () => {
  const { security } = fixture({ allowRules: [] });
  const result = await security.authorize(request);
  assert.equal(result.decision, SecurityDecision.ABSTAIN);
  assert.equal(result.allowed, false);
  assert.equal(result.reason, "no-matching-allow-rule");
});

test("explicit DENY dominates a matching ALLOW", async () => {
  const { security } = fixture({
    denyRules: [{ action: "camera.read", resource: "device:camera:0", purpose: "user-consented-preview" }],
  });
  const result = await security.authorize(request);
  assert.equal(result.decision, SecurityDecision.DENY);
  assert.equal(result.allowed, false);
  assert.equal(result.reason, "explicit-policy-deny");
});

test("missing or unauthenticated principal fails closed", async () => {
  const { security } = fixture({ authenticate: async () => null });
  const result = await security.authorize(request);
  assert.equal(result.decision, SecurityDecision.DENY);
  assert.equal(result.reason, "principal-unauthenticated");
});

test("caller identity cannot override authenticated principal binding", async () => {
  const { security } = fixture({ verifyCapability: async () => claims({ sub: "principal:attacker" }) });
  const result = await security.authorize({ ...request, principalId: "principal:trusted-process" });
  assert.equal(result.decision, SecurityDecision.DENY);
  assert.equal(result.reason, "capability-invalid-or-out-of-scope");
});

test("expired, wrong-audience and unsigned capabilities fail closed", async t => {
  await t.test("expired", async () => {
    const { security } = fixture({ verifyCapability: async () => claims({ exp: 1 }) });
    const result = await security.authorize(request);
    assert.equal(result.allowed, false);
  });
  await t.test("wrong audience", async () => {
    const { security } = fixture({ verifyCapability: async () => claims({ aud: "other-app" }) });
    const result = await security.authorize(request);
    assert.equal(result.allowed, false);
  });
  await t.test("unsigned or unverifiable", async () => {
    const { security } = fixture({ verifyCapability: async () => null });
    const result = await security.authorize(request);
    assert.equal(result.allowed, false);
  });
});

test("revoked capability is denied", async () => {
  const { security } = fixture({ isRevoked: async () => true });
  const result = await security.authorize(request);
  assert.equal(result.decision, SecurityDecision.DENY);
  assert.equal(result.reason, "capability-revoked");
});

test("capability scope must match action, resource and purpose exactly", async () => {
  const { security } = fixture({
    verifyCapability: async () => claims({ resources: ["device:camera:1"] }),
  });
  const result = await security.authorize(request);
  assert.equal(result.decision, SecurityDecision.DENY);
  assert.equal(result.reason, "capability-scope-mismatch");
});

test("revocation verifier failure fails closed", async () => {
  const { security } = fixture({ isRevoked: async () => { throw new Error("revocation store unavailable"); } });
  const result = await security.authorize(request);
  assert.equal(result.decision, SecurityDecision.DENY);
  assert.equal(result.reason, "security-check-failed");
});

test("authentication timeout fails closed", async () => {
  const { security } = fixture({
    timeoutMs: 5,
    authenticate: () => new Promise(() => {}),
  });
  const result = await security.authorize(request);
  assert.equal(result.decision, SecurityDecision.DENY);
  assert.equal(result.reason, "security-check-timeout");
});

test("missing or failed evidence append can never release ALLOW", async () => {
  const { security } = fixture({ appendEvent: async () => { throw new Error("ledger unavailable"); } });
  const result = await security.authorize(request);
  assert.equal(result.decision, SecurityDecision.DENY);
  assert.equal(result.allowed, false);
  assert.equal(result.evidenceRecorded, false);
  assert.equal(result.reason, "security-evidence-unavailable");
});

test("malformed requests are denied and produce evidence", async () => {
  const { security, events } = fixture();
  const result = await security.authorize({ ...request, action: "" });
  assert.equal(result.decision, SecurityDecision.DENY);
  assert.equal(result.reason, "invalid-request");
  assert.equal(events.length, 1);
  assert.equal(events[0].data.payload.decision, "DENY");
});

test("sequential decisions have monotonic sequence and logical clock", async () => {
  const { security, events } = fixture();
  await security.authorize(request);
  await security.authorize({ ...request, purpose: "different-purpose" });
  assert.deepEqual(events.map(event => event.data.sequence), [1, 2]);
  assert.deepEqual(events.map(event => event.data.payload.logical_clock.counter), [1, 2]);
});

test("malformed session and correlation IDs are replaced with valid UUIDs", async () => {
  const { security, events } = fixture();
  await security.authorize({ ...request, sessionId: "attacker-controlled", correlationId: "not-a-uuid" });
  assert.match(events[0].data.payload.session_id, /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i);
  assert.match(events[0].data.payload.correlation_id, /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i);
});

test("concurrent decisions serialize evidence sequence allocation", async () => {
  const { security, events } = fixture({
    appendEvent: async record => {
      await new Promise(resolve => setTimeout(resolve, 2));
      const sequence = events.length + 1;
      const previousHash = events.at(-1)?.data.entry_hash ?? "0".repeat(64);
      const entryHash = createHash("sha256").update(JSON.stringify({ sequence, previousHash, record })).digest("hex");
      const event = {
        schema: "heavenzfire.event.v1", event_id: randomUUID(), event_type: "memory.recorded",
        occurred_at: record.occurred_at, producer: record.producer, subject_ref: record.subject_ref,
        data: { entry_id: randomUUID(), sequence, memory_type: record.memory_type, payload: record.payload,
          previous_hash: previousHash, entry_hash: entryHash },
      };
      events.push(event);
      return event;
    },
  });
  const results = await Promise.all([
    security.authorize(request),
    security.authorize(request),
    security.authorize(request),
    security.authorize(request),
  ]);
  assert.ok(results.every(result => result.allowed));
  assert.deepEqual(events.map(event => event.data.sequence), [1, 2, 3, 4]);
  assert.deepEqual(events.map(event => event.data.payload.logical_clock.counter), [1, 2, 3, 4]);
});

test("a noncanonical or incomplete ledger receipt cannot authorize", async () => {
  const { security } = fixture({ appendEvent: async () => ({ schema: "heavenzfire.event.v1" }) });
  const result = await security.authorize(request);
  assert.equal(result.decision, SecurityDecision.DENY);
  assert.equal(result.allowed, false);
  assert.equal(result.evidenceRecorded, false);
  assert.equal(result.reason, "security-evidence-unavailable");
});

test("ledger receipt must bind to the evaluated decision", async () => {
  const { security } = fixture({
    appendEvent: async record => ({
      schema: "heavenzfire.event.v1",
      event_id: randomUUID(),
      event_type: "memory.recorded",
      occurred_at: record.occurred_at,
      producer: record.producer,
      subject_ref: record.subject_ref,
      data: {
        entry_id: randomUUID(), sequence: 1, memory_type: record.memory_type,
        payload: { ...record.payload, decision: "DENY" },
        previous_hash: "0".repeat(64), entry_hash: "a".repeat(64),
      },
    }),
  });
  const result = await security.authorize(request);
  assert.equal(result.decision, SecurityDecision.DENY);
  assert.equal(result.allowed, false);
  assert.equal(result.evidenceRecorded, false);
});
