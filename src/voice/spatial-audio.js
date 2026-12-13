"use strict";

/** Thin Three.js PositionalAudio integration; caller owns scene/listener lifecycle. */
class SpatialVoiceOutput {
  constructor(positionalAudio, { refDistance = 1, maxDistance = 18, rolloffFactor = 1.2 } = {}) {
    if (!positionalAudio || typeof positionalAudio.setRefDistance !== "function") throw new TypeError("A Three.js PositionalAudio instance is required");
    this.audio = positionalAudio;
    this.audio.setRefDistance(refDistance);
    this.audio.setMaxDistance?.(maxDistance);
    this.audio.setRolloffFactor?.(rolloffFactor);
  }
  attachTo(mesh) {
    if (!mesh || typeof mesh.add !== "function") throw new TypeError("Audio anchor must be an Object3D");
    mesh.add(this.audio);
    return this;
  }
  setPosition(x, y, z) {
    const p = this.audio.position;
    if (p?.set) p.set(x, y, z);
    else throw new Error("PositionalAudio has no position vector");
  }
  play(buffer) {
    if (!buffer) throw new TypeError("Audio buffer is required");
    this.audio.setBuffer(buffer);
    this.audio.setLoop(false);
    this.audio.play();
  }
  stop() { if (this.audio.isPlaying) this.audio.stop(); }
  dispose() { this.stop(); this.audio.disconnect?.(); }
}
module.exports = { SpatialVoiceOutput };
