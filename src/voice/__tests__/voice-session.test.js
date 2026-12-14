"use strict";

const { VoiceEventLedger, CONTRACT } = require("../event-ledger");
const { VoiceSession } = require("../voice-session");
const { STATES, VoiceStateMachine } = require("../voice-state");

const fixedNow = () => "2026-12-14T08:00:00.000Z";

function fakeController() {
  const machine = new VoiceStateMachine();
  return {
    machine,
    get state() { return machine.state; },
    speechOutput: { stop: jest.fn().mockResolvedValue(undefined) },
    start: jest.fn(async () => { machine.transition(STATES.REQUESTING); machine.transition(STATES.READY); return { state: STATES.READY, sampleRate: 48000 }; }),
    stop: jest.fn(async () => { if (machine.state !== STATES.STOPPING) machine.transition(STATES.STOPPING); machine.transition(STATES.IDLE); return { stopped: true }; }),
    setPushToTalk: jest.fn(),
    speak: jest.fn(async () => "played")
  };
}

describe("heavenzfire.event.v1 voice ledger", () => {
  test("appends a verifiable hash chain and replays only verified records", async () => {
    const ledger = new VoiceEventLedger({ actor: "instance-12" });
    await ledger.append("voice.consent.granted", { source: "user-action" }, { at: fixedNow() });
    await ledger.append("voice.capture.started", { deviceSelected: false, sampleRate: 48000 }, { at: fixedNow() });
    expect((await ledger.verify()).valid).toBe(true);
    const replay = await ledger.replay(ledger.export());
    expect(replay).toHaveLength(2);
    expect(replay[0].contract).toBe(CONTRACT);
    replay[1].payload.sampleRate = 1;
    expect((await ledger.verify(replay)).valid).toBe(false);
  });

  test("serializes concurrent appends without duplicate sequence numbers", async () => {
    const ledger = new VoiceEventLedger();
    await Promise.all([
      ledger.append("voice.consent.granted", { source: "user-action" }, { at: fixedNow() }),
      ledger.append("voice.capture.started", { deviceSelected: false, sampleRate: null }, { at: fixedNow() }),
      ledger.append("voice.ptt.started", {}, { at: fixedNow() })
    ]);
    expect(ledger.snapshot().map(event => event.sequence)).toEqual([1, 2, 3]);
    expect((await ledger.verify()).valid).toBe(true);
  });

  test("rejects transcript/audio content and unknown event types", async () => {
    const ledger = new VoiceEventLedger();
    await expect(ledger.append("voice.transcript.metadata", { transcript: "private words" }, { at: fixedNow() })).rejects.toThrow(/prohibited/);
    await expect(ledger.append("voice.transcript.metadata", { note: "still private text" }, { at: fixedNow() })).rejects.toThrow(/privacy-sensitive/);
    await expect(ledger.append("voice.audio.uploaded", {}, { at: fixedNow() })).rejects.toThrow(/Unsupported/);
  });

  test("refuses writes when Web Crypto is unavailable", async () => {
    const ledger = new VoiceEventLedger({ cryptoProvider: null });
    await expect(ledger.append("voice.capture.started", { deviceSelected: false, sampleRate: null }, { at: fixedNow() })).rejects.toThrow(/Web Crypto/);
  });
});

describe("VoiceSession consent and lifecycle boundary", () => {
  test("requires explicit consent before capture and PTT", async () => {
    const controller = fakeController();
    const ledger = new VoiceEventLedger();
    const session = new VoiceSession({ controller, ledger, now: fixedNow });
    await expect(session.start()).rejects.toThrow(/consent/);
    await expect(session.setPushToTalk(true)).rejects.toThrow(/consent/);
    await session.grantConsent();
    await session.start();
    await session.setPushToTalk(true);
    expect(controller.start).toHaveBeenCalledTimes(1);
    expect(controller.setPushToTalk).toHaveBeenCalledWith(true);
    expect((await ledger.verify()).valid).toBe(true);
  });

  test("records transcript metadata only and revocation stops capture", async () => {
    const controller = fakeController();
    const ledger = new VoiceEventLedger();
    const session = new VoiceSession({ controller, ledger, now: fixedNow });
    await session.grantConsent();
    await session.start();
    await session.setPushToTalk(true);
    await session.recordTranscriptMetadata({ characters: 42, partial: true, language: "en-US" });
    await session.revokeConsent();
    expect(controller.stop).toHaveBeenCalledTimes(1);
    expect(session.consent).toBe(false);
    expect(ledger.export()).not.toContain("private words");
    expect(ledger.snapshot().some(e => e.type === "voice.transcript.metadata")).toBe(true);
    expect(ledger.snapshot().some(e => e.type === "voice.capture.stopped")).toBe(true);
  });


  test("cancels a late microphone grant after consent is revoked", async () => {
    const controller = fakeController();
    let resolveStart;
    controller.start.mockImplementation(() => new Promise(resolve => { resolveStart = resolve; }));
    controller.stop = jest.fn(async () => ({ stopped: true }));
    const session = new VoiceSession({ controller, ledger: new VoiceEventLedger(), now: fixedNow });
    await session.grantConsent();
    const starting = session.start();
    await Promise.resolve();
    await session.revokeConsent();
    resolveStart({ state: STATES.READY, sampleRate: 48000 });
    await expect(starting).rejects.toThrow(/consent changed/);
    expect(controller.stop).toHaveBeenCalledTimes(1);
    expect(session.captureActive).toBe(false);
  });

  test("rejects transcript metadata outside active PTT and invalid language tags", async () => {
    const session = new VoiceSession({ controller: fakeController(), ledger: new VoiceEventLedger(), now: fixedNow });
    await session.grantConsent();
    await session.start();
    await expect(session.recordTranscriptMetadata({ characters: 1 })).rejects.toThrow(/push-to-talk/);
    await session.setPushToTalk(true);
    await expect(session.recordTranscriptMetadata({ characters: 1, language: "../../evil" })).rejects.toThrow(/BCP-47/);
  });
});
