"use strict";

const { VoiceController } = require("../voice-controller");
const { STATES } = require("../voice-state");

class FakeAudioContext {
  constructor() { this.sampleRate = 48000; this.state = "running"; }
  createMediaStreamSource() { return { connect() {}, disconnect() {} }; }
  createAnalyser() { return { fftSize: 0, getFloatTimeDomainData(samples) { samples.fill(0); }, disconnect() {} }; }
  async resume() {}
  async close() { this.state = "closed"; }
}
function fakeStream() {
  const track = { readyState: "live", stop() { this.readyState = "ended"; } };
  return { track, getTracks: () => [track] };
}
const scheduler = { requestAnimationFrame: () => 1, cancelAnimationFrame: jest.fn() };

function makeController({ mediaDevices, speechInput = null, speechOutput = null } = {}) {
  return new VoiceController({
    mediaDevices: mediaDevices || { getUserMedia: async () => fakeStream() },
    AudioContextCtor: FakeAudioContext,
    speechInput,
    speechOutput,
    frameScheduler: scheduler
  });
}

describe("VoiceController cancellation hardening", () => {
  test("barge-in cancels prior playback without stale completion resetting new playback", async () => {
    const completions = [];
    const speechOutput = {
      start: jest.fn(text => new Promise(resolve => completions.push({ text, resolve }))),
      stop: jest.fn(async () => {})
    };
    const controller = makeController({ speechOutput });
    await controller.start();
    const first = controller.speak("first utterance");
    await Promise.resolve();
    expect(controller.state).toBe(STATES.SPEAKING);
    const second = controller.speak("second utterance");
    await Promise.resolve();
    await Promise.resolve();
    expect(speechOutput.start).toHaveBeenCalledTimes(2);
    expect(controller.state).toBe(STATES.SPEAKING);
    completions[0].resolve("cancelled");
    await expect(first).resolves.toBe("cancelled");
    expect(controller.state).toBe(STATES.SPEAKING);
    completions[1].resolve("complete");
    await expect(second).resolves.toBe("complete");
    expect(controller.state).toBe(STATES.READY);
    await controller.stop();
  });

  test("stop waits for both speech adapters before reporting completion", async () => {
    let releaseInput, releaseOutput;
    const speechInput = { start: jest.fn(), stop: jest.fn(() => new Promise(resolve => { releaseInput = resolve; })) };
    const speechOutput = { start: jest.fn(), stop: jest.fn(() => new Promise(resolve => { releaseOutput = resolve; })) };
    const stream = fakeStream();
    const controller = makeController({ mediaDevices: { getUserMedia: async () => stream }, speechInput, speechOutput });
    await controller.start();
    let settled = false;
    const stopping = controller.stop().then(value => { settled = true; return value; });
    await Promise.resolve();
    expect(releaseInput).toBeDefined();
    expect(releaseOutput).toBeDefined();
    expect(settled).toBe(false);
    releaseInput();
    await Promise.resolve();
    expect(settled).toBe(false);
    releaseOutput();
    await expect(stopping).resolves.toMatchObject({ stopped: true, tracksStopped: true });
    expect(stream.track.readyState).toBe("ended");
  });

  test("late microphone permission grant is stopped before stop resolves", async () => {
    let grant;
    const stream = fakeStream();
    const controller = makeController({ mediaDevices: { getUserMedia: () => new Promise(resolve => { grant = resolve; }) } });
    const starting = controller.start();
    const stopping = controller.stop();
    grant(stream);
    await starting;
    await expect(stopping).resolves.toMatchObject({ stopped: true, tracksStopped: true, trackCount: 1 });
    expect(stream.track.readyState).toBe("ended");
    expect(controller.state).toBe(STATES.IDLE);
  });
});
