import test from "node:test";
import assert from "node:assert/strict";
import { createWebcamEventReporter } from "../src/webcam/webcam-event-ledger.js";
import { WebcamPipeline } from "../src/webcam/webcam-pipeline.js";

function fakeHarness(onStateChange) {
  const track = {
    kind: "video", readyState: "live",
    addEventListener() {}, removeEventListener() {},
    getSettings() { return { deviceId: "private-camera-id" }; },
    stop() { this.readyState = "ended"; },
  };
  const mediaDevices = {
    async getUserMedia() {
      return { getTracks: () => [track], getVideoTracks: () => [track] };
    },
  };
  const video = { async play() {}, pause() {}, removeAttribute() {}, load() {}, srcObject: null };
  class VideoTexture { dispose() {} }
  const pipeline = new WebcamPipeline({
    mediaDevices, THREE: { VideoTexture, LinearFilter: "linear" },
    videoElementFactory: () => video, onStateChange,
  });
  return { pipeline, track };
}

test("publishes only versioned, privacy-minimized lifecycle events to the injected ledger", async () => {
  const events = [];
  const reporter = createWebcamEventReporter({
    ledger: { append(event) { events.push(event); } },
    clock: () => new Date("2026-12-14T08:00:00.000Z"),
    idFactory: ({ sequence }) => `test-event-${sequence}`,
  });
  const { pipeline } = fakeHarness(reporter);
  await pipeline.start({ consentGranted: true, deviceId: "private-camera-id" });
  const shutdown = await pipeline.disconnect();

  assert.equal(shutdown.verified, true);
  assert.deepEqual(events.map((event) => event.payload.state), ["requesting", "live", "stopping", "idle"]);
  for (const event of events) {
    assert.equal(event.schema, "heavenzfire.event.v1");
    assert.equal(event.source, "uf-05.webcam-eyes");
    assert.equal(event.event_type, "webcam.state.changed");
    assert.equal(event.payload.component, "webcam-eyes");
    assert.equal(Object.hasOwn(event.payload, "deviceId"), false);
    assert.equal(JSON.stringify(event).includes("private-camera-id"), false);
  }
  assert.equal(events[2].payload.reason, "disconnect");
  assert.equal(events[3].payload.shutdown_verified, true);
});

test("sanitizes unrecognized reasons and isolates synchronous ledger failures", () => {
  const errors = [];
  const reporter = createWebcamEventReporter({
    ledger: { append() { throw new Error("ledger unavailable"); } },
    clock: () => new Date("2026-12-14T08:00:00.000Z"),
    idFactory: () => "event-1",
    onError(error) { errors.push(error.message); },
  });
  const event = reporter({ state: "error", reason: "https://example.invalid/exfiltrate" });
  assert.equal(event.payload.reason, undefined);
  assert.deepEqual(errors, ["ledger unavailable"]);
});

test("isolates invalid clocks and failing event ID factories from camera lifecycle", () => {
  const errors = [];
  const reporter = createWebcamEventReporter({
    ledger: { append() { assert.fail("invalid event must not be appended"); } },
    clock: () => "not-a-date",
    idFactory: () => "unused",
    onError(error) { errors.push(error.name); },
  });
  assert.doesNotThrow(() => reporter({ state: "live" }));
  assert.deepEqual(errors, ["RangeError"]);
});

test("requires an append-capable local ledger", () => {
  assert.throws(() => createWebcamEventReporter({ ledger: {} }), /append\(event\)/);
});
