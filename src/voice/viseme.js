"use strict";

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

/** Maps live amplitude to a neutral/open mouth blend. Phoneme adapters may override visemes. */
class VisemeDriver {
  constructor({ floor = 0.012, ceiling = 0.12, smoothing = 0.32, onViseme = () => {} } = {}) {
    this.floor = floor; this.ceiling = ceiling; this.smoothing = smoothing;
    this.onViseme = onViseme; this.value = 0;
  }
  update(rms, phoneme = null) {
    const target = clamp((rms - this.floor) / (this.ceiling - this.floor), 0, 1);
    this.value += (target - this.value) * this.smoothing;
    const frame = { mouthOpen: this.value, viseme: phoneme || (this.value > 0.55 ? "AA" : this.value > 0.12 ? "A" : "sil"), jawOpen: this.value * 0.72 };
    this.onViseme(frame);
    return frame;
  }
  reset() { this.value = 0; this.onViseme({ mouthOpen: 0, viseme: "sil", jawOpen: 0 }); }
}
module.exports = { VisemeDriver };
