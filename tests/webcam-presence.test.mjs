import test from "node:test";
import assert from "node:assert/strict";
import { WebcamPresence } from "../src/presence/webcam-presence.mjs";

function track(kind = "video") {
  const listeners = new Map();
  return {
    kind, readyState: "live", stopCount: 0,
    stop() { this.stopCount++; this.readyState = "ended"; },
    addEventListener(name, fn) { listeners.set(name, fn); },
    removeEventListener(name) { listeners.delete(name); },
    fire(name) { listeners.get(name)?.(); },
  };
}
const stream = (...tracks) => ({ getTracks: () => tracks });
function adapter(result = { ok: true, decision: 1 }) {
  const calls = [];
  return {
    calls,
    async attach(args) { calls.push(["attach", args]); return result; },
    async detach(...args) { calls.push(["detach", ...args]); return { ok: true }; },
  };
}
function preview() {
  return { muted: false, playsInline: false, srcObject: null, played: 0, paused: 0,
    async play() { this.played++; }, pause() { this.paused++; } };
}

test("does not acquire camera until explicit start; attaches video only and previews locally muted", async () => {
  const camera = track(); const media = { calls: 0, async getUserMedia() { this.calls++; return stream(camera); } };
  const host = adapter(); const video = preview(); const controller = new WebcamPresence({ mediaDevices: media, presenceAdapter: host, previewElement: video });
  assert.equal(media.calls, 0);
  assert.equal(controller.health().frame_access, false);
  const result = await controller.start({ consentRef: "consent-1", capabilityRef: "cap-1" });
  assert.equal(result.ok, true); assert.equal(media.calls, 1);
  assert.equal(host.calls[0][1].kind, "camera"); assert.equal(host.calls[0][1].stream.getTracks()[0], camera);
  assert.equal(video.srcObject.getTracks()[0], camera); assert.equal(video.muted, true); assert.equal(video.playsInline, true);
  await controller.stop(); assert.equal(camera.readyState, "ended"); assert.equal(video.srcObject, null);
});

test("missing consent references never trigger a permission prompt", async () => {
  let calls = 0; const controller = new WebcamPresence({ mediaDevices: { async getUserMedia() { calls++; } }, presenceAdapter: adapter() });
  const result = await controller.start({}); assert.equal(result.reason, "consent_references_required"); assert.equal(calls, 0);
});

test("permission denial returns safe failure state without stream retention", async () => {
  const controller = new WebcamPresence({ mediaDevices: { async getUserMedia() { const e = new Error("denied"); e.name = "NotAllowedError"; throw e; } }, presenceAdapter: adapter() });
  const result = await controller.start({ consentRef: "c", capabilityRef: "p" });
  assert.equal(result.reason, "permission_unavailable"); assert.equal(result.errorName, "NotAllowedError"); assert.equal(controller.health().camera_attached, false);
});

test("late permission grant after cancel is stopped and never attached", async () => {
  let resolveGrant; const camera = track(); const media = { getUserMedia: () => new Promise(resolve => { resolveGrant = resolve; }) };
  const host = adapter(); const controller = new WebcamPresence({ mediaDevices: media, presenceAdapter: host });
  const pending = controller.start({ consentRef: "c", capabilityRef: "p" });
  assert.equal(controller.cancelPending(), true); resolveGrant(stream(camera));
  const result = await pending; assert.equal(result.reason, "request_cancelled"); assert.equal(camera.readyState, "ended"); assert.equal(host.calls.length, 0);
});

test("authorization denial stops acquired camera stream", async () => {
  const camera = track(); const host = adapter({ ok: false, decision: 0, reason: "authorization_not_granted" });
  const controller = new WebcamPresence({ mediaDevices: { async getUserMedia() { return stream(camera); } }, presenceAdapter: host });
  const result = await controller.start({ consentRef: "c", capabilityRef: "p" });
  assert.equal(result.ok, false); assert.equal(camera.readyState, "ended"); assert.equal(controller.health().camera_attached, false);
});

test("audio or mixed tracks are rejected and all supplied tracks are stopped", async () => {
  const video = track("video"), audio = track("audio");
  const controller = new WebcamPresence({ mediaDevices: { async getUserMedia() { return stream(video, audio); } }, presenceAdapter: adapter() });
  const result = await controller.start({ consentRef: "c", capabilityRef: "p" });
  assert.equal(result.reason, "invalid_camera_stream"); assert.equal(video.readyState, "ended"); assert.equal(audio.readyState, "ended");
});

test("track-ended event tears down preview and adapter attachment", async () => {
  const camera = track(); const host = adapter(); const video = preview();
  const controller = new WebcamPresence({ mediaDevices: { async getUserMedia() { return stream(camera); } }, presenceAdapter: host, previewElement: video });
  await controller.start({ consentRef: "c", capabilityRef: "p" }); camera.fire("ended");
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(controller.health().camera_attached, false); assert.equal(video.srcObject, null);
  assert.ok(host.calls.some(call => call[0] === "detach" && call[1] === "camera"));
});

test("duplicate start and dispose are safe; no camera restart after disposal", async () => {
  const camera = track(); let calls = 0; const controller = new WebcamPresence({ mediaDevices: { async getUserMedia() { calls++; return stream(camera); } }, presenceAdapter: adapter() });
  await controller.start({ consentRef: "c", capabilityRef: "p" });
  assert.equal((await controller.start({ consentRef: "c", capabilityRef: "p" })).reason, "already_active_or_pending");
  await controller.dispose(); assert.equal(camera.readyState, "ended");
  assert.equal((await controller.start({ consentRef: "c", capabilityRef: "p" })).reason, "disposed"); assert.equal(calls, 1);
});

test("adapter exception closes tracks and returns controller to error state", async () => {
  const camera = track(); const host = adapter(); host.attach = async () => { throw new Error("adapter unavailable"); };
  const controller = new WebcamPresence({ mediaDevices: { async getUserMedia() { return stream(camera); } }, presenceAdapter: host });
  const result = await controller.start({ consentRef: "c", capabilityRef: "p" });
  assert.equal(result.reason, "presence_adapter_unavailable"); assert.equal(camera.readyState, "ended");
});

test("cancel during authorization blocks a second acquisition until the first settles", async () => {
  const camera = track(); let resolveAttach; let acquisitions = 0;
  const host = adapter(); host.attach = () => new Promise(resolve => { resolveAttach = resolve; });
  const controller = new WebcamPresence({
    mediaDevices: { async getUserMedia() { acquisitions++; return stream(camera); } },
    presenceAdapter: host,
  });
  const pending = controller.start({ consentRef: "c1", capabilityRef: "p1" });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(controller.cancelPending(), true);
  assert.equal((await controller.start({ consentRef: "c2", capabilityRef: "p2" })).reason, "already_active_or_pending");
  resolveAttach({ ok: true, decision: 1 });
  assert.equal((await pending).reason, "request_cancelled");
  assert.equal(acquisitions, 1);
  assert.equal(camera.readyState, "ended");
});
