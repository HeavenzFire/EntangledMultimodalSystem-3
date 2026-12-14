import test from "node:test";
import assert from "node:assert/strict";
import { PresenceAdapter } from "../src/presence/presence-adapter.mjs";

function makeTrack(kind) {
  return {
    kind,
    readyState: "live",
    stop() { this.readyState = "ended"; },
  };
}

function makeStream(...tracks) {
  return { getTracks: () => tracks };
}

function makeContext(decision = 1) {
  const events = [];
  return {
    sessionId: "session-test",
    events,
    async authorize(request) {
      return {
        decision,
        consent_ref: request.consent_ref,
        capability_ref: request.capability_ref,
      };
    },
    async emit(type, payload, metadata) {
      events.push({ type, payload, metadata });
    },
  };
}

test("camera attaches only after exact +1 authorization and emits metadata only", async () => {
  const adapter = new PresenceAdapter();
  const ctx = makeContext(1);
  await adapter.start(ctx);
  const track = makeTrack("video");
  const result = await adapter.attach({
    kind: "camera",
    stream: makeStream(track),
    consentRef: "consent-camera-1",
    capabilityRef: "cap-camera-1",
  });
  assert.equal(result.ok, true);
  assert.equal(result.decision, 1);
  assert.equal((await adapter.snapshot()).media[0].live_track_count, 1);
  assert.equal(ctx.events[0].type, "presence.media.state");
  assert.equal("stream" in ctx.events[0].payload, false);
  assert.equal("device_id" in ctx.events[0].payload, false);
  await adapter.stop();
  assert.equal(track.readyState, "ended");
});

test("DENY and ABSTAIN stop supplied tracks and never attach", async () => {
  for (const decision of [-1, 0]) {
    const adapter = new PresenceAdapter();
    await adapter.start(makeContext(decision));
    const track = makeTrack("audio");
    const result = await adapter.attach({
      kind: "microphone",
      stream: makeStream(track),
      consentRef: "consent-mic",
      capabilityRef: "cap-mic",
    });
    assert.equal(result.ok, false);
    assert.equal(result.decision, decision);
    assert.equal(track.readyState, "ended");
    assert.equal((await adapter.snapshot()).media.length, 0);
  }
});

test("consent revocation stops only streams bound to that consent reference", async () => {
  const adapter = new PresenceAdapter();
  const ctx = makeContext(1);
  await adapter.start(ctx);
  const camera = makeTrack("video");
  const microphone = makeTrack("audio");
  await adapter.attach({ kind: "camera", stream: makeStream(camera), consentRef: "c1", capabilityRef: "p1" });
  await adapter.attach({ kind: "microphone", stream: makeStream(microphone), consentRef: "c2", capabilityRef: "p2" });
  const result = await adapter.onEvent({ type: "consent.revoked", payload: { consent_ref: "c1" } });
  assert.deepEqual(result.revoked_kinds, ["camera"]);
  assert.equal(camera.readyState, "ended");
  assert.equal(microphone.readyState, "live");
  await adapter.stop();
  assert.equal(microphone.readyState, "ended");
});

test("invalid or mixed-kind streams fail closed and are stopped", async () => {
  const adapter = new PresenceAdapter();
  await adapter.start(makeContext(1));
  const video = makeTrack("video");
  const audio = makeTrack("audio");
  const result = await adapter.attach({
    kind: "camera",
    stream: makeStream(video, audio),
    consentRef: "c1",
    capabilityRef: "p1",
  });
  assert.equal(result.reason, "unexpected_track_kind");
  assert.equal(video.readyState, "ended");
  assert.equal(audio.readyState, "ended");
});

test("duplicate attachment does not replace or leak the existing stream", async () => {
  const adapter = new PresenceAdapter();
  await adapter.start(makeContext(1));
  const first = makeTrack("video");
  const second = makeTrack("video");
  await adapter.attach({ kind: "camera", stream: makeStream(first), consentRef: "c1", capabilityRef: "p1" });
  const result = await adapter.attach({ kind: "camera", stream: makeStream(second), consentRef: "c2", capabilityRef: "p2" });
  assert.equal(result.reason, "media_kind_already_attached");
  assert.equal(first.readyState, "live");
  assert.equal(second.readyState, "ended");
  await adapter.stop();
});

test("missing host authorization fails during start without side effects", async () => {
  const adapter = new PresenceAdapter();
  await assert.rejects(() => adapter.start({ emit: async () => {} }), /authorize and emit/);
  assert.equal((await adapter.health()).status, "failed");
});

test("failed active-event append rolls back and stops the acquired stream", async () => {
  const adapter = new PresenceAdapter();
  const ctx = makeContext(1);
  ctx.emit = async () => { throw new Error("ledger unavailable"); };
  await adapter.start(ctx);
  const track = makeTrack("video");
  const result = await adapter.attach({
    kind: "camera",
    stream: makeStream(track),
    consentRef: "c1",
    capabilityRef: "p1",
  });
  assert.equal(result.reason, "event_commit_unavailable");
  assert.equal(track.readyState, "ended");
  assert.equal((await adapter.snapshot()).media.length, 0);
});

test("shutdown closes every stream even when lifecycle event appends fail", async () => {
  const adapter = new PresenceAdapter();
  const ctx = makeContext(1);
  await adapter.start(ctx);
  const camera = makeTrack("video");
  const microphone = makeTrack("audio");
  await adapter.attach({ kind: "camera", stream: makeStream(camera), consentRef: "c1", capabilityRef: "p1" });
  await adapter.attach({ kind: "microphone", stream: makeStream(microphone), consentRef: "c2", capabilityRef: "p2" });
  ctx.emit = async () => { throw new Error("ledger unavailable"); };
  const result = await adapter.stop();
  assert.equal(result.ok, false);
  assert.equal(camera.readyState, "ended");
  assert.equal(microphone.readyState, "ended");
  assert.equal((await adapter.health()).status, "failed");
});
