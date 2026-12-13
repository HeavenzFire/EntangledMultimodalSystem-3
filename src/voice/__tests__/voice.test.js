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
});
