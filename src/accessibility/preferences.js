'use strict';

const DEFAULT_PREFERENCES = Object.freeze({
  reducedMotion: false, pauseAmbientMotion: false, highContrast: false,
  textScale: 1, captionsEnabled: true, audioDescriptionsEnabled: false
});
const clamp = (n, min, max) => Math.min(max, Math.max(min, n));

class AccessibilityPreferences {
  constructor(initial = {}) { this.value = this.#validate({ ...DEFAULT_PREFERENCES, ...initial }); this.listeners = new Set(); }
  #validate(value) {
    const scale = Number(value.textScale);
    if (!Number.isFinite(scale)) throw new TypeError('textScale must be finite');
    return Object.freeze({
      reducedMotion: Boolean(value.reducedMotion), pauseAmbientMotion: Boolean(value.pauseAmbientMotion),
      highContrast: Boolean(value.highContrast), textScale: clamp(scale, 0.8, 2),
      captionsEnabled: Boolean(value.captionsEnabled), audioDescriptionsEnabled: Boolean(value.audioDescriptionsEnabled)
    });
  }
  get() { return this.value; }
  update(patch) {
    this.value = this.#validate({ ...this.value, ...patch });
    for (const listener of this.listeners) listener(this.value);
    return this.value;
  }
  subscribe(listener) {
    if (typeof listener !== 'function') throw new TypeError('listener required');
    this.listeners.add(listener); listener(this.value);
    return () => this.listeners.delete(listener);
  }
  applyTo(root) {
    if (!root?.style?.setProperty) throw new TypeError('A style-capable root element is required');
    const p = this.value;
    root.dataset.motion = p.reducedMotion ? 'reduced' : 'full';
    root.dataset.contrast = p.highContrast ? 'high' : 'standard';
    root.style.setProperty('--hf-accessibility-text-scale', String(p.textScale));
    root.style.setProperty('--hf-motion-duration', p.reducedMotion ? '0.001ms' : '1ms');
    root.style.setProperty('--hf-motion-iterations', p.pauseAmbientMotion ? '1' : 'infinite');
    return p;
  }
  static fromMediaPreferences(matchMedia = globalThis.matchMedia) {
    const reduced = typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
    const contrast = typeof matchMedia === 'function' && matchMedia('(prefers-contrast: more)').matches;
    return new AccessibilityPreferences({ reducedMotion: reduced, highContrast: contrast });
  }
}

function motionPolicy(preferences, { essential = false } = {}) {
  if (essential) return Object.freeze({ allowed: true, durationScale: 1, reason: 'essential interaction' });
  if (preferences.reducedMotion || preferences.pauseAmbientMotion) {
    return Object.freeze({ allowed: false, durationScale: 0, reason: 'user motion preference' });
  }
  return Object.freeze({ allowed: true, durationScale: 1, reason: 'default' });
}

module.exports = { AccessibilityPreferences, DEFAULT_PREFERENCES, motionPolicy };
