/**
 * Frame-time governor for real-time 3D scenes.
 * Uses rolling frame-time quantiles and hysteresis; never assumes a fixed refresh rate.
 */
export class FrameBudgetEnforcer {
  constructor({ targetFps = 60, sampleWindow = 120, overBudgetRatio = 1.08,
    underBudgetRatio = 0.72, consecutiveFrames = 12, clock = () => performance.now() } = {}) {
    if (!(targetFps > 0) || !Number.isInteger(sampleWindow) || sampleWindow < 8)
      throw new RangeError("targetFps must be positive and sampleWindow must be >= 8");
    this.budgetMs = 1000 / targetFps;
    this.samples = new Float64Array(sampleWindow);
    this.cursor = 0; this.count = 0; this.over = 0; this.under = 0;
    this.overBudgetRatio = overBudgetRatio; this.underBudgetRatio = underBudgetRatio;
    this.consecutiveFrames = consecutiveFrames; this.clock = clock; this.last = null;
    this.droppedFrames = 0; this.totalFrames = 0;
  }
  beginFrame(now = this.clock()) { if (this.last !== null) this.record(now - this.last); this.last = now; }
  endFrame(now = this.clock()) { if (this.last !== null) { this.record(now - this.last); this.last = now; } }
  record(frameMs) {
    if (!Number.isFinite(frameMs) || frameMs < 0) throw new RangeError("frameMs must be finite and >= 0");
    this.samples[this.cursor] = frameMs; this.cursor = (this.cursor + 1) % this.samples.length;
    this.count = Math.min(this.count + 1, this.samples.length); this.totalFrames++;
    if (frameMs > this.budgetMs) this.droppedFrames++;
    const p95 = this.percentile(0.95);
    if (p95 > this.budgetMs * this.overBudgetRatio) { this.over++; this.under = 0; }
    else if (p95 < this.budgetMs * this.underBudgetRatio) { this.under++; this.over = 0; }
    else { this.over = 0; this.under = 0; }
    return this.snapshot();
  }
  percentile(q) {
    if (this.count === 0) return 0;
    const values = Array.from(this.samples.slice(0, this.count)).sort((a,b)=>a-b);
    return values[Math.min(values.length - 1, Math.ceil(q * values.length) - 1)];
  }
  snapshot() {
    const p95 = this.percentile(0.95);
    return Object.freeze({ budgetMs: this.budgetMs, samples: this.count, p95Ms: p95,
      fpsP95: p95 > 0 ? 1000 / p95 : Infinity, droppedFrameRatio: this.totalFrames ? this.droppedFrames / this.totalFrames : 0,
      pressure: this.over >= this.consecutiveFrames ? "high" : this.under >= this.consecutiveFrames ? "low" : "nominal" });
  }
  resetClock() { this.last = null; }
}
