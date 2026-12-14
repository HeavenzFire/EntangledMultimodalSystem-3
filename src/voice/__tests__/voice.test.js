"use strict";

const { EnergyVAD } = require("../vad");
const { VisemeDriver } = require("../viseme");
const { VoiceStateMachine, STATES } = require("../voice-state");
const { assertLocalAdapter } = require("../local-adapters");

describe("EnergyVAD", () => {
  test("requires consecutive active frames and hysteresis release", () => {
    const vad = new EnergyVAD({ threshold: 0.1, releaseThreshold: 0.05, attackFrames: 2, releaseFrames: 2 });
    const loud = new Float32Array(64).fill(0.2);
    const quiet = new Float32Array(64).fill(0.01);
    expect(vad.measure(loud).active).toBe(false);
    expect(vad.measure(loud).active).toBe(true);
    expect(vad.measure(quiet).active).toBe(true);
    expect(vad.measure(quiet).active).toBe(false);
  });
  test("empty frames are safe and reset is deterministic", () => {
    const vad = new EnergyVAD();
    expect(vad.measure([])).toMatchObject({ rms: 0, active: false });
    vad.reset();
    expect(vad.active).toBe(false);
  });
  test("rejects invalid threshold ordering", () => {
    expect(() => new EnergyVAD({ threshold: 0.1, releaseThreshold: 0.2 })).toThrow(RangeError);
  });
});

describe("VisemeDriver", () => {
  test("smooths mouth opening and resets to silence", () => {
    const frames = [];
    const driver = new VisemeDriver({ smoothing: 1, onViseme: frame => frames.push(frame) });
    expect(driver.update(0.12).mouthOpen).toBe(1);
    driver.reset();
    expect(frames.at(-1)).toMatchObject({ mouthOpen: 0, viseme: "sil" });
  });
});

describe("VoiceStateMachine", () => {
  test("accepts legal transitions and rejects illegal transitions", () => {
    const machine = new VoiceStateMachine();
    machine.transition(STATES.REQUESTING);
    machine.transition(STATES.READY);
    expect(() => machine.transition(STATES.IDLE)).toThrow(/Illegal voice transition/);
  });
});

describe("local adapter boundary", () => {
  test("requires explicit local declaration", () => {
    expect(() => assertLocalAdapter({ start() {} }, "test")).toThrow(/local: true/);
  });
  test("rejects non-loopback endpoints", () => {
    expect(() => assertLocalAdapter({ local: true, endpoint: "https://example.com", start() {} }, "test")).toThrow(/loopback-only/);
    expect(assertLocalAdapter({ local: true, endpoint: "http://127.0.0.1:5000", start() {} }, "test")).toBeTruthy();
  });
  test("local wrappers retain trust metadata for controller enforcement", () => {
    const { LocalSpeechInput, LocalSpeechOutput } = require("../local-adapters");
    expect(new LocalSpeechInput({ local: true, start() {} }).local).toBe(true);
    expect(new LocalSpeechOutput({ local: true, start() {} }).local).toBe(true);
  });
  test("controller rejects injected adapters without an explicit local declaration", () => {
    const { VoiceController } = require("../voice-controller");
    expect(() => new VoiceController({ speechInput: { start() {} } })).toThrow(/local: true/);
    expect(() => new VoiceController({ speechOutput: { local: true, endpoint: "https://example.com", start() {} } })).toThrow(/loopback-only/);
  });
});

const { VoiceController } = require("../voice-controller");

describe("VoiceController lifecycle", () => {
  test("requests audio only and verifies every microphone track is stopped", async () => {
    const track = { readyState: "live", stop() { this.readyState = "ended"; } };
    const stream = { getTracks: () => [track] };
    const mediaDevices = { getUserMedia: jest.fn(async constraints => {
      expect(constraints.audio).toBeTruthy();
      expect(constraints.video).toBe(false);
      return stream;
    }) };
    class MockAudioContext {
      constructor() { this.sampleRate = 48000; this.state = "running"; }
      createMediaStreamSource() { return { connect() {}, disconnect() {} }; }
      createAnalyser() { return { fftSize: 0, getFloatTimeDomainData(a) { a.fill(0); }, disconnect() {} }; }
      async resume() {}
      async close() { this.state = "closed"; }
    }
    const scheduler = { requestAnimationFrame: () => 1, cancelAnimationFrame: jest.fn() };
    const controller = new VoiceController({ mediaDevices, AudioContextCtor: MockAudioContext, frameScheduler: scheduler });
    await controller.start();
    expect(controller.state).toBe(STATES.READY);
    const result = await controller.stop();
    expect(result).toEqual({ stopped: true, tracksStopped: true, trackCount: 1 });
    expect(track.readyState).toBe("ended");
    expect(controller.state).toBe(STATES.IDLE);
    expect(scheduler.cancelAnimationFrame).toHaveBeenCalledWith(1);
  });
});

describe("VoiceController adversarial cleanup", () => {
  test("synchronous adapter stop failures cannot prevent microphone teardown", async () => {
    const track = { readyState: "live", stop() { this.readyState = "ended"; } };
    const stream = { getTracks: () => [track] };
    const mediaDevices = { getUserMedia: async () => stream };
    class MockAudioContext {
      constructor() { this.sampleRate = 48000; this.state = "running"; }
      createMediaStreamSource() { return { connect() {}, disconnect() {} }; }
      createAnalyser() { return { fftSize: 0, getFloatTimeDomainData(a) { a.fill(0); }, disconnect() {} }; }
      async resume() {}
      async close() { this.state = "closed"; }
    }
    const controller = new VoiceController({
      mediaDevices,
      AudioContextCtor: MockAudioContext,
      frameScheduler: { requestAnimationFrame: () => 1, cancelAnimationFrame() {} },
      speechInput: { local: true, start() {}, stop() { throw new Error("adapter stop failure"); } }
    });
    await controller.start();
    const result = await controller.stop();
    await Promise.resolve();
    expect(result.tracksStopped).toBe(true);
    expect(track.readyState).toBe("ended");
    expect(controller.state).toBe(STATES.IDLE);
  });
});
