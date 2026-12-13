import test from "node:test";
import assert from "node:assert/strict";
import { WebcamPipeline, WEBCAM_STATES } from "../src/webcam/webcam-pipeline.js";
import { listVideoInputs } from "../src/webcam/device-catalog.js";

function harness({ playReject = false } = {}) {
  const tracks = [];
  const calls = [];
  const mediaDevices = {
    async enumerateDevices() {
      return [
        { kind: "audioinput", deviceId: "mic" },
        { kind: "videoinput", deviceId: "cam-a", label: "Front camera" },
        { kind: "videoinput", deviceId: "cam-b", label: "" },
      ];
    },
    async getUserMedia(constraints) {
      calls.push(constraints);
      const track = {
        kind: "video", readyState: "live", listeners: new Map(),
        addEventListener(name, fn) { this.listeners.set(name, fn); },
        removeEventListener(name) { this.listeners.delete(name); },
        getSettings() { return { deviceId: "cam-a" }; },
        stop() { this.readyState = "ended"; },
      };
      tracks.push(track);
      return { getTracks: () => [track], getVideoTracks: () => [track] };
    },
  };
  const video = {
    srcObject: null, async play() { if (playReject) throw new Error("play failed"); },
    pause() { this.paused = true; }, removeAttribute() {}, load() {},
  };
  class VideoTexture {
    constructor(source) { this.source = source; this.disposed = false; }
    dispose() { this.disposed = true; }
  }
  const THREE = { VideoTexture, LinearFilter: "linear", SRGBColorSpace: "srgb" };
  const pipeline = new WebcamPipeline({ mediaDevices, THREE, videoElementFactory: () => video });
  return { pipeline, tracks, calls, video };
}

test("enumerates only video inputs and masks blank labels", async () => {
  const { pipeline } = harness();
  assert.deepEqual(await listVideoInputs(pipeline.mediaDevices), [
    { deviceId: "cam-a", label: "Front camera", groupId: "" },
    { deviceId: "cam-b", label: "Camera 2", groupId: "" },
  ]);
});

test("refuses to activate without explicit affirmative consent", async () => {
  const { pipeline, calls } = harness();
  await assert.rejects(pipeline.start(), /Explicit camera consent/);
  await assert.rejects(pipeline.start({ consentGranted: false }), /Explicit camera consent/);
  assert.equal(calls.length, 0);
  assert.equal(pipeline.state, WEBCAM_STATES.IDLE);
});

test("requests video only, honors device selection, and attaches a live texture", async () => {
  const { pipeline, calls, video } = harness();
  await pipeline.start({ consentGranted: true, deviceId: "cam-a" });
  assert.deepEqual(calls[0], { video: { deviceId: { exact: "cam-a" } }, audio: false });
  assert.equal(video.muted, true);
  const material = { map: "prior-texture", needsUpdate: false };
  const texture = pipeline.attachToMesh({ material });
  assert.equal(material.map, texture);
  assert.equal(texture.source, video);
  assert.equal(material.needsUpdate, true);
  const report = await pipeline.stop();
  assert.equal(report.verified, true);
  assert.equal(material.map, "prior-texture");
  assert.equal(texture.disposed, true);
});

test("disconnect stops every track, detaches video, and verifies ended state", async () => {
  const { pipeline, tracks, video } = harness();
  await pipeline.start({ consentGranted: true });
  const result = await pipeline.disconnect();
  assert.equal(tracks.length, 1);
  assert.equal(tracks[0].readyState, "ended");
  assert.equal(result.verified, true);
  assert.equal(result.tracks.every((track) => track.stopped), true);
  assert.equal(video.srcObject, null);
  assert.equal(pipeline.state, WEBCAM_STATES.IDLE);
});

test("playback failure releases the acquired stream", async () => {
  const { pipeline, tracks } = harness({ playReject: true });
  await assert.rejects(pipeline.start({ consentGranted: true }), /play failed/);
  assert.equal(tracks[0].readyState, "ended");
  assert.equal(pipeline.stream, null);
  assert.equal(pipeline.video, null);
});

test("ended track triggers fail-closed shutdown", async () => {
  const { pipeline, tracks } = harness();
  await pipeline.start({ consentGranted: true });
  const ended = tracks[0].listeners.get("ended");
  tracks[0].readyState = "ended";
  ended();
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(pipeline.stream, null);
  assert.equal(pipeline.state, WEBCAM_STATES.IDLE);
});

test("dispose is terminal and idempotent", async () => {
  const { pipeline } = harness();
  await pipeline.start({ consentGranted: true });
  const first = await pipeline.dispose();
  assert.equal(first.verified, true);
  assert.equal(pipeline.state, WEBCAM_STATES.DISPOSED);
  await assert.rejects(pipeline.start({ consentGranted: true }), /disposed/);
  await pipeline.dispose();
  assert.equal(pipeline.state, WEBCAM_STATES.DISPOSED);
});

test("camera switch stops the old stream before requesting the new one", async () => {
  const { pipeline, tracks } = harness();
  await pipeline.start({ consentGranted: true });
  await pipeline.start({ consentGranted: true, deviceId: "cam-b" });
  assert.equal(tracks[0].readyState, "ended");
  assert.equal(tracks.length, 2);
  await pipeline.stop();
  assert.equal(tracks[1].readyState, "ended");
});

test("video element construction failure still stops acquired camera tracks", async () => {
  const base = harness();
  const pipeline = new WebcamPipeline({
    mediaDevices: base.pipeline.mediaDevices,
    THREE: base.pipeline.THREE,
    videoElementFactory: () => { throw new Error("DOM unavailable"); },
  });
  await assert.rejects(pipeline.start({ consentGranted: true }), /DOM unavailable/);
  assert.equal(base.tracks[0].readyState, "ended");
  assert.equal(pipeline.stream, null);
});

test("disposing while permission is pending cannot resurrect the pipeline", async () => {
  let resolveCapture;
  const base = harness();
  const mediaDevices = {
    enumerateDevices: base.pipeline.mediaDevices.enumerateDevices,
    getUserMedia: () => new Promise((resolve) => { resolveCapture = resolve; }),
  };
  const pipeline = new WebcamPipeline({ mediaDevices, THREE: base.pipeline.THREE, videoElementFactory: () => base.video });
  const starting = pipeline.start({ consentGranted: true });
  await pipeline.dispose();
  const track = {
    kind: "video", readyState: "live", stop() { this.readyState = "ended"; },
    addEventListener() {}, removeEventListener() {}, getSettings() { return {}; },
  };
  resolveCapture({ getTracks: () => [track], getVideoTracks: () => [track] });
  await assert.rejects(starting, /disposed while permission was pending/);
  assert.equal(track.readyState, "ended");
  assert.equal(pipeline.state, WEBCAM_STATES.DISPOSED);
});
