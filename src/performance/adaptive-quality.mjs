/** Discrete quality governor with cooldown, hysteresis and bounded transitions. */
export class AdaptiveQualityController {
  constructor({ levels = ["low","medium","high","ultra"], initial = "high", cooldownMs = 2500,
    now = () => performance.now(), onChange = () => {} } = {}) {
    if (!levels.length || new Set(levels).size !== levels.length || !levels.includes(initial))
      throw new TypeError("levels must be unique and include initial");
    this.levels = [...levels]; this.index = levels.indexOf(initial); this.cooldownMs = cooldownMs;
    this.now = now; this.onChange = onChange; this.lastChange = -Infinity;
  }
  get current() { return this.levels[this.index]; }
  update(frameStats, timestamp = this.now()) {
    if (!frameStats || !["high","low","nominal"].includes(frameStats.pressure)) throw new TypeError("invalid frameStats.pressure");
    if (timestamp - this.lastChange < this.cooldownMs || frameStats.pressure === "nominal") return this.current;
    const next = Math.max(0, Math.min(this.levels.length - 1, this.index + (frameStats.pressure === "high" ? -1 : 1)));
    if (next !== this.index) {
      const previous = this.current; this.index = next; this.lastChange = timestamp;
      this.onChange(Object.freeze({ previous, current: this.current, reason: frameStats.pressure, timestamp }));
    }
    return this.current;
  }
  set(level, timestamp = this.now()) {
    const next = this.levels.indexOf(level); if (next < 0) throw new RangeError("unknown quality level");
    if (next !== this.index) { const previous=this.current; this.index=next; this.lastChange=timestamp;
      this.onChange(Object.freeze({ previous, current:this.current, reason:"manual", timestamp })); }
    return this.current;
  }
}
