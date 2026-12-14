"use strict";

const { STATES } = require("./voice-state");

/** Consent and event-contract boundary around VoiceController. Transcript bodies never enter the ledger. */
class VoiceSession {
  constructor({ controller, ledger, actor = "voice-session", now = () => new Date().toISOString() } = {}) {
    if (!controller || typeof controller.start !== "function" || typeof controller.stop !== "function") throw new TypeError("VoiceSession requires a VoiceController-compatible instance");
    if (!ledger || typeof ledger.append !== "function") throw new TypeError("VoiceSession requires a heavenzfire.event.v1 ledger");
    this.controller = controller;
    this.ledger = ledger;
    this.actor = actor;
    this.now = now;
    this.consent = false;
    this.captureActive = false;
    this.pttActive = false;
    this.generation = 0;
  }

  async _emit(type, payload = {}) {
    return this.ledger.append(type, payload, { actor: this.actor, at: this.now() });
  }

  async grantConsent({ source = "user-action" } = {}) {
    if (source !== "user-action") throw new Error("Microphone consent must originate from an explicit user action");
    if (this.consent) return { granted: true, unchanged: true };
    await this._emit("voice.consent.granted", { source });
    this.consent = true;
    return { granted: true };
  }

  async revokeConsent() {
    if (!this.consent) return { revoked: true, unchanged: true };
    this.consent = false;
    this.generation++;
    this.pttActive = false;
    try {
      if (this.captureActive) {
        await this.controller.stop();
        this.captureActive = false;
        await this._emit("voice.capture.stopped");
      }
    } finally {
      this.captureActive = false;
      await this._emit("voice.consent.revoked");
    }
    return { revoked: true };
  }

  async start(options = {}) {
    if (!this.consent) throw new Error("Microphone consent is required before capture can start");
    if (this.captureActive) return { state: this.controller.state, unchanged: true };
    const generation = ++this.generation;
    const result = await this.controller.start(options);
    if (!this.consent || generation !== this.generation) {
      await this.controller.stop();
      throw new Error("Voice capture was cancelled because consent changed during microphone startup");
    }
    this.captureActive = true;
    try {
      await this._emit("voice.capture.started", { deviceSelected: Boolean(options.deviceId), sampleRate: Number.isFinite(result?.sampleRate) ? result.sampleRate : null });
    } catch (error) {
      this.captureActive = false;
      await this.controller.stop();
      throw error;
    }
    return result;
  }

  async setPushToTalk(pressed) {
    if (pressed && (!this.consent || !this.captureActive)) throw new Error("Push-to-talk requires consented active capture");
    const next = Boolean(pressed);
    if (next === this.pttActive) return { active: next, unchanged: true };
    this.pttActive = next;
    this.controller.setPushToTalk(next);
    try {
      await this._emit(next ? "voice.ptt.started" : "voice.ptt.stopped");
    } catch (error) {
      this.pttActive = false;
      this.controller.setPushToTalk(false);
      throw error;
    }
    return { active: next };
  }

  async recordTranscriptMetadata({ characters, partial = false, language = "und" } = {}) {
    if (!this.captureActive || !this.pttActive) throw new Error("Transcript metadata requires an active push-to-talk session");
    if (!Number.isInteger(characters) || characters < 0 || characters > 100000) throw new RangeError("characters must be an integer from 0 to 100000");
    if (typeof language !== "string" || !/^[a-z]{2,3}(?:-[A-Z]{2})?$/.test(language)) throw new TypeError("language must be a compact BCP-47 language tag");
    await this._emit("voice.transcript.metadata", { characters, partial: Boolean(partial), language });
  }

  async speak(text, { bargeIn = true, ...options } = {}) {
    if (typeof text !== "string" || !text.trim()) throw new TypeError("Playback text must be a non-empty string");
    if (!this.captureActive || !this.consent) throw new Error("Playback requires an active consented voice session");
    if (this.controller.state === STATES.SPEAKING && bargeIn) {
      await this.controller.speechOutput?.stop?.();
      if (this.controller.state === STATES.SPEAKING) this.controller.machine.transition(STATES.READY);
      await this._emit("voice.playback.stopped", { reason: "barge-in" });
    } else if (this.controller.state === STATES.SPEAKING) {
      throw new Error("Playback is already active; barge-in is disabled");
    }
    await this._emit("voice.playback.started", { characters: text.length });
    try {
      return await this.controller.speak(text, options);
    } finally {
      await this._emit("voice.playback.stopped", { reason: "complete-or-cancelled" });
    }
  }

  async stop() {
    if (!this.captureActive) return { stopped: true, unchanged: true };
    this.generation++;
    this.pttActive = false;
    try {
      const result = await this.controller.stop();
      return result;
    } finally {
      this.captureActive = false;
      await this._emit("voice.capture.stopped");
    }
  }
}

module.exports = { VoiceSession };
