"use strict";

/** Frame-energy VAD. It classifies activity; it does not retain or record audio. */
class EnergyVAD {
  constructor({ threshold = 0.018, releaseThreshold = 0.010, attackFrames = 3, releaseFrames = 12 } = {}) {
    if (!(threshold > releaseThreshold && releaseThreshold >= 0)) throw new RangeError("VAD thresholds must satisfy threshold > releaseThreshold >= 0");
    this.threshold = threshold;
    this.releaseThreshold = releaseThreshold;
    this.attackFrames = attackFrames;
    this.releaseFrames = releaseFrames;
    this.active = false;
    this.attack = 0;
    this.release = 0;
  }
  measure(samples) {
    if (!samples || samples.length === 0) return { rms: 0, active: this.active, changed: false };
    let sum = 0;
    for (let i = 0; i < samples.length; i++) sum += samples[i] * samples[i];
    const rms = Math.sqrt(sum / samples.length);
    const wasActive = this.active;
    if (!this.active) {
      this.attack = rms >= this.threshold ? this.attack + 1 : 0;
      if (this.attack >= this.attackFrames) { this.active = true; this.release = 0; }
    } else {
      this.release = rms <= this.releaseThreshold ? this.release + 1 : 0;
      if (this.release >= this.releaseFrames) { this.active = false; this.attack = 0; }
    }
    return { rms, active: this.active, changed: wasActive !== this.active };
  }
  reset() { this.active = false; this.attack = 0; this.release = 0; }
}
module.exports = { EnergyVAD };
