import test from "node:test";
import assert from "node:assert/strict";
import {
  normalizePoseObservation, createPoseEvent, publishPoseObservation,
  PoseProtocolError, POSE_EVENT_TYPE, registerPoseEventContract
} from "../src/avatar/pose-protocol.mjs";

const consent = { granted: true, reference: "consent:session-42" };
const now = 1_800_000_000_000;
const sample = (overrides = {}) => ({
  observedAtMs: now - 10,
  coordinateSpace: "mediapipe_normalized_image",
  landmarks: Array.from({ length: 33 }, (_, index) => ({
    index, x: 0.25, y: 0.5, z: 0.1, visibility: 0.9, presence: 0.8
  })),
  ...overrides
});
const envelope = () => ({
  event_id: "550e8400-e29b-41d4-a716-446655440000",
  stream_id: "pose:session-42",
  sequence: 1,
  logical_clock: { node_id: "node-local-1", counter: 1 },
  session_id: "550e8400-e29b-41d4-a716-446655440001",
  producer: { component_id: "uf08.pose", instance_id: "instance-8", version: "1.0.0" },
  aggregate: { type: "avatar", id: "avatar-session-42", revision: 1 },
  correlation_id: "550e8400-e29b-41d4-a716-446655440002"
});
const normalize = (input = sample(), opts = {}) =>
  normalizePoseObservation(input, { consent, nowMs: now, ...opts });

test("normalizes a complete observation and returns immutable, minimized data", () => {
  const result = normalize();
  assert.equal(result.landmarkCount, 33);
  assert.equal(result.quality, "accepted");
  assert.equal(result.confidence.mean, 0.85);
  assert.equal(Object.isFrozen(result), true);
  assert.equal(Object.isFrozen(result.landmarks[0]), true);
  assert.equal("frame" in result, false);
  assert.equal("image" in result, false);
});

test("requires explicit consent and a non-empty consent reference", () => {
  assert.throws(() => normalizePoseObservation(sample(), { nowMs: now }), e => e.code === "CONSENT_REQUIRED");
  assert.throws(() => normalizePoseObservation(sample(), { nowMs: now, consent: { granted: true } }), e => e.code === "CONSENT_REFERENCE_REQUIRED");
  assert.throws(() => normalizePoseObservation(sample(), { nowMs: now, consent: { granted: false, reference: "x" } }), e => e.code === "CONSENT_REQUIRED");
});

test("rejects stale, future, invalid and unsupported timestamps/spaces", () => {
  assert.throws(() => normalize(sample({ observedAtMs: now - 5001 })), e => e.code === "STALE_OBSERVATION");
  assert.throws(() => normalize(sample({ observedAtMs: now + 251 })), e => e.code === "FUTURE_OBSERVATION");
  assert.throws(() => normalize(sample({ observedAtMs: Infinity })), e => e.code === "INVALID_TIMESTAMP");
  assert.throws(() => normalize(sample({ coordinateSpace: "world" })), e => e.code === "UNSUPPORTED_COORDINATE_SPACE");
});

test("rejects insufficient, excessive, duplicate and invalid landmarks", () => {
  assert.throws(() => normalize(sample({ landmarks: [] })), e => e.code === "INVALID_LANDMARK_COUNT");
  assert.throws(() => normalize(sample({ landmarks: Array.from({length:34},(_,index)=>({index,x:0,y:0,z:0})) })), e => e.code === "INVALID_LANDMARK_COUNT");
  const duplicate = sample(); duplicate.landmarks[1].index = 0;
  assert.throws(() => normalize(duplicate), e => e.code === "DUPLICATE_LANDMARK_INDEX");
  for (const patch of [{x: NaN}, {y: 1.1}, {z: Infinity}, {visibility: -0.1}, {presence: 2}, {unexpected: true}]) {
    const bad = sample(); Object.assign(bad.landmarks[0], patch);
    assert.throws(() => normalize(bad));
  }
});

test("marks low-confidence data degraded without inventing semantic labels", () => {
  const low = sample();
  low.landmarks.forEach(p => { p.visibility = 0.1; p.presence = 0.2; });
  const result = normalize(low);
  assert.equal(result.quality, "degraded");
  assert.equal("emotion" in result, false);
  assert.equal("intent" in result, false);
});

test("projects validated observations to private canonical event payload", () => {
  const event = createPoseEvent(normalize(), envelope());
  assert.equal(event.schema, "heavenzfire.event.v1");
  assert.equal(event.type, POSE_EVENT_TYPE);
  assert.equal(event.classification, "private");
  assert.deepEqual(event.consent_refs, ["consent:session-42"]);
  assert.equal(event.payload.landmark_count, 33);
  assert.equal("frame" in event.payload, false);
  assert.equal("producer" in event, true);
});

test("requires host-generated canonical metadata; rejects malformed envelope", () => {
  assert.throws(() => createPoseEvent(normalize(), {}), e => e.code === "ENVELOPE_FIELD_REQUIRED");
  const bad = envelope(); bad.sequence = 0;
  assert.throws(() => createPoseEvent(normalize(), bad), e => e.code === "INVALID_ENVELOPE_METADATA");
});

test("revalidates observations at the event boundary instead of trusting caller objects", () => {
  const forged = structuredClone(normalize());
  forged.landmarks[0].raw_frame = "must-not-cross-boundary";
  assert.throws(() => createPoseEvent(forged, envelope()), e => e.code === "UNKNOWN_LANDMARK_FIELD");
});

test("registers an event-specific payload validator with the canonical registry", () => {
  const { registerPoseEventContract } = requireNotImported();
  const calls = [];
  const registry = { register: (type, validator) => { calls.push({ type, validator }); return registry; } };
  assert.equal(registerPoseEventContract(registry), registry);
  assert.equal(calls[0].type, POSE_EVENT_TYPE);
  const event = createPoseEvent(normalize(), envelope());
  assert.deepEqual(calls[0].validator(event.payload), []);
  assert.ok(calls[0].validator({ ...event.payload, raw_frame: "forbidden" }).length > 0);
});

test("publishes only through injected bus and authenticated principal", async () => {
  const calls = [];
  const eventBus = { publish: async (...args) => { calls.push(args); return "accepted"; } };
  await assert.rejects(() => publishPoseObservation({
    observation: normalize(), envelope: envelope(), eventBus
  }), e => e.code === "PRINCIPAL_REQUIRED");
  const result = await publishPoseObservation({
    observation: normalize(), envelope: envelope(), eventBus, principal: { id: "local-user" }
  });
  assert.equal(result, "accepted");
  assert.equal(calls.length, 1);
  assert.equal(calls[0][0].type, POSE_EVENT_TYPE);
  assert.equal(calls[0][1].principal.id, "local-user");
});
