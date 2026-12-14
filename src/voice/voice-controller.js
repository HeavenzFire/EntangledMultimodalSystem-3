"use strict";

const { STATES, VoiceStateMachine } = require("./voice-state");
const { EnergyVAD } = require("./vad");
const { VisemeDriver } = require("./viseme");

/**
 * Permission-gated, non-recording microphone controller.
 * No MediaRecorder, network calls, upload path, or persistent audio buffer is used.
 */
class VoiceController {
  constructor({
    mediaDevices = globalThis.navigator?.mediaDevices,
    AudioContextCtor = globalThis.AudioContext || globalThis.webkitAudioContext,
    vad = new EnergyVAD(),
    visemes = new VisemeDriver(),
    onSpeechStart = () => {}, onSpeechEnd = () => {}, onTranscript = () => {}, onError = () => {},
    onLevel = () => {}, speechInput = null, speechOutput = null, frameScheduler = globalThis
  } = {}) {
    this.mediaDevices = mediaDevices; this.AudioContextCtor = AudioContextCtor;
    this.vad = vad; this.visemes = visemes;
    this.onSpeechStart = onSpeechStart; this.onSpeechEnd = onSpeechEnd; this.onTranscript = onTranscript;
    this.speechInput = speechInput; this.speechOutput = speechOutput; this.onError = onError; this.onLevel = onLevel; this.frameScheduler = frameScheduler;
    this.machine = new VoiceStateMachine();
    this.stream = null; this.pendingCapture = null; this.context = null; this.source = null; this.analyser = null;
    this.samples = null; this.raf = null; this.pushToTalk = false; this.vadEnabled = true;
    this.deviceId = null; this.generation = 0; this.playbackGeneration = 0;
  }
  get state() { return this.machine.state; }
  async start({ deviceId } = {}) {
    if (!this.mediaDevices?.getUserMedia || !this.AudioContextCtor) throw new Error("Microphone capture requires getUserMedia and Web Audio support");
    if (!this.machine.is(STATES.IDLE, STATES.ERROR)) throw new Error(`Cannot start from ${this.state}`);
    const generation = ++this.generation;
    this.machine.transition(STATES.REQUESTING);
    try {
      const audio = deviceId ? { deviceId: { exact: deviceId }, echoCancellation: true, noiseSuppression: true, autoGainControl: true } :
        { echoCancellation: true, noiseSuppression: true, autoGainControl: true };
      this.pendingCapture = this.mediaDevices.getUserMedia({ audio, video: false });
      this.stream = await this.pendingCapture;
      this.pendingCapture = null;
      if (generation !== this.generation) { this._stopTracks(); return; }
      this.deviceId = deviceId || null;
      this.context = new this.AudioContextCtor();
      this.source = this.context.createMediaStreamSource(this.stream);
      this.analyser = this.context.createAnalyser();
      this.analyser.fftSize = 1024;
      this.samples = new Float32Array(this.analyser.fftSize);
      this.source.connect(this.analyser);
      await this.context.resume?.();
      if (generation !== this.generation) { await this.stop(); return; }
      this.machine.transition(STATES.READY);
      this._tick(generation);
      return { state: this.state, deviceId: this.deviceId, sampleRate: this.context.sampleRate };
    } catch (error) {
      await this._releaseResources();
      if (this.machine.state !== STATES.STOPPING && this.machine.state !== STATES.IDLE) this.machine.transition(STATES.ERROR, { message: error.message });
      this.onError(error); throw error;
    }
  }
  setPushToTalk(pressed) {
    this.pushToTalk = Boolean(pressed);
    if (!this.pushToTalk) {
      this.vad.reset(); Promise.resolve(this.speechInput?.stop?.()).catch(this.onError);
      if (this.state === STATES.LISTENING) this.machine.transition(STATES.READY);
      this.onSpeechEnd({ reason: "release" });
    }
  }
  setVADEnabled(enabled) { this.vadEnabled = Boolean(enabled); this.vad.reset(); }
  _tick(generation) {
    if (generation !== this.generation || !this.analyser || this.state === STATES.STOPPING) return;
    this.analyser.getFloatTimeDomainData(this.samples);
    const result = this.vad.measure(this.samples);
    if (this.state !== STATES.SPEAKING) this.visemes.update(result.rms);
    this.onLevel({ rms: result.rms, active: result.active });
    const speaking = this.pushToTalk && (!this.vadEnabled || result.active);
    if (speaking && this.state === STATES.READY) {
      this.machine.transition(STATES.LISTENING); this.onSpeechStart({ source: "microphone", rms: result.rms });
      Promise.resolve(this.speechInput?.start({ onText: text => this.onTranscript(text), onPartial: text => this.onTranscript(text, { partial: true }) })).catch(this.onError);
    } else if (!speaking && this.state === STATES.LISTENING) {
      this.machine.transition(STATES.READY); Promise.resolve(this.speechInput?.stop?.()).catch(this.onError); this.onSpeechEnd({ reason: "vad-or-ptt" });
    }
    this.raf = this.frameScheduler.requestAnimationFrame(() => this._tick(generation));
  }
  async speak(text, options = {}) {
    if (!this.speechOutput || typeof text !== "string" || !text.trim()) throw new Error("A local speech output adapter and non-empty text are required");
    if (this.state === STATES.SPEAKING) {
      await this.speechOutput.stop?.();
      if (this.state === STATES.SPEAKING) this.machine.transition(STATES.READY);
    }
    if (!this.machine.is(STATES.READY, STATES.LISTENING)) throw new Error(`Cannot speak from ${this.state}`);
    const playbackGeneration = ++this.playbackGeneration;
    await this.speechInput?.stop?.();
    if (this.state === STATES.LISTENING) this.onSpeechEnd({ reason: "playback" });
    this.machine.transition(STATES.SPEAKING);
    try {
      return await this.speechOutput.start(text, { ...options, onViseme: frame => this.visemes.onViseme(frame) });
    } finally {
      if (playbackGeneration === this.playbackGeneration && this.state === STATES.SPEAKING) this.machine.transition(STATES.READY);
    }
  }
  async stop() {
    if (this.state === STATES.IDLE) return { stopped: true, tracksStopped: true };
    ++this.generation;
    if (this.state !== STATES.STOPPING) this.machine.transition(STATES.STOPPING);
    // getUserMedia cannot be aborted while the browser permission prompt is open.
    // Await its settlement so a late-granted stream is stopped before stop() reports success.
    if (this.pendingCapture) { try { await this.pendingCapture; } catch (_) {} this.pendingCapture = null; }
    this.pushToTalk = false;
    ++this.playbackGeneration;
    await Promise.allSettled([
      Promise.resolve().then(() => this.speechInput?.stop?.()),
      Promise.resolve().then(() => this.speechOutput?.stop?.())
    ]);
    const tracks = this.stream?.getTracks?.() || [];
    await this._releaseResources();
    this.vad.reset(); this.visemes.reset();
    this.machine.transition(STATES.IDLE);
    return { stopped: true, tracksStopped: tracks.every(t => t.readyState === "ended"), trackCount: tracks.length };
  }
  _stopTracks() {
    for (const track of this.stream?.getTracks?.() || []) track.stop();
  }
  async _releaseResources() {
    if (this.raf !== null) this.frameScheduler.cancelAnimationFrame?.(this.raf);
    this.raf = null;
    this.source?.disconnect?.(); this.analyser?.disconnect?.();
    this._stopTracks();
    const context = this.context;
    this.stream = this.context = this.source = this.analyser = this.samples = null;
    if (context && context.state !== "closed") await context.close();
  }
}
module.exports = { VoiceController };
