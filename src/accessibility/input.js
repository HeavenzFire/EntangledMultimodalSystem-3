'use strict';

/**
 * Input adapters normalize alternate controllers into semantic actions.
 * No adapter opens a device, requests permission, or starts a background loop.
 */
const DEFAULT_KEYS = Object.freeze({
  ArrowUp: 'move.forward', ArrowDown: 'move.backward',
  ArrowLeft: 'move.left', ArrowRight: 'move.right',
  Enter: 'activate', Escape: 'cancel', ' ': 'activate',
  Tab: 'focus.next', Backspace: 'focus.previous'
});

class InputRouter {
  constructor({ onAction, keyMap = DEFAULT_KEYS } = {}) {
    if (typeof onAction !== 'function') throw new TypeError('onAction is required');
    this.onAction = onAction;
    this.keyMap = { ...keyMap };
    this.disposers = new Set();
    this.gamepadButtons = new Map();
    this.closed = false;
  }
  dispatch(action, detail = {}) {
    if (this.closed || typeof action !== 'string' || !action) return false;
    this.onAction(Object.freeze({ action, source: detail.source || 'unknown', value: detail.value, at: detail.at ?? Date.now() }));
    return true;
  }
  attachKeyboard(target) {
    if (!target?.addEventListener) throw new TypeError('Keyboard event target required');
    const handler = event => {
      const action = this.keyMap[event.key];
      if (!action || event.isComposing || (event.repeat && action === 'activate')) return;
      if (['activate', 'cancel', 'focus.next', 'focus.previous'].includes(action)) event.preventDefault();
      this.dispatch(action, { source: 'keyboard', value: event.key });
    };
    target.addEventListener('keydown', handler);
    return this.#own(() => target.removeEventListener('keydown', handler));
  }
  /** Feed a Gamepad API snapshot; caller owns polling cadence and visibility lifecycle. */
  feedGamepad(gamepad, { deadzone = 0.22 } = {}) {
    if (!gamepad || !Array.isArray(gamepad.axes) || !Array.isArray(gamepad.buttons)) return false;
    const axis = (n) => Math.abs(gamepad.axes[n] || 0) >= deadzone ? gamepad.axes[n] : 0;
    const x = axis(0), y = axis(1);
    if (y < 0) this.dispatch('move.forward', { source: 'gamepad', value: y });
    if (y > 0) this.dispatch('move.backward', { source: 'gamepad', value: y });
    if (x < 0) this.dispatch('move.left', { source: 'gamepad', value: x });
    if (x > 0) this.dispatch('move.right', { source: 'gamepad', value: x });
    const padId = gamepad.index ?? gamepad.id ?? 'default';
    [0, 1].forEach((index) => {
      const key = String(padId) + ':' + index;
      const pressed = Boolean(gamepad.buttons[index]?.pressed);
      const wasPressed = this.gamepadButtons.get(key) || false;
      if (pressed && !wasPressed) this.dispatch(index === 0 ? 'activate' : 'cancel', { source: 'gamepad', value: 1 });
      this.gamepadButtons.set(key, pressed);
    });
    return true;
  }
  resetGamepad(gamepadIndex) {
    const prefix = String(gamepadIndex) + ':';
    for (const key of this.gamepadButtons.keys()) if (key.startsWith(prefix)) this.gamepadButtons.delete(key);
  }
  /** Switch scanning and other assistive devices call this semantic bridge. */
  attachSwitch(subscribe) {
    if (typeof subscribe !== 'function') throw new TypeError('subscribe(callback) required');
    const unsubscribe = subscribe(action => this.dispatch(action, { source: 'switch' }));
    if (typeof unsubscribe !== 'function') throw new TypeError('Switch subscription must return an unsubscribe function');
    return this.#own(unsubscribe);
  }
  /** Eye-gaze vendor SDKs plug in here. Consent is explicit; raw gaze samples are not retained. */
  attachGaze(subscribe, { consent = false, confidence = 0.85, dwellMs = 650, now = () => Date.now() } = {}) {
    if (!consent) throw new Error('Eye-gaze input requires explicit user consent');
    if (typeof subscribe !== 'function') throw new TypeError('subscribe(callback) required');
    const dwell = new Map();
    const unsubscribe = subscribe(sample => {
      if (!sample || !Number.isFinite(sample.confidence) || sample.confidence < confidence || typeof sample.targetAction !== 'string') {
        dwell.clear(); return;
      }
      for (const target of dwell.keys()) if (target !== sample.targetAction) dwell.delete(target);
      const start = dwell.get(sample.targetAction) ?? now();
      dwell.set(sample.targetAction, start);
      if (now() - start >= dwellMs) {
        this.dispatch(sample.targetAction, { source: 'eye-gaze' });
        dwell.delete(sample.targetAction);
      }
    });
    if (typeof unsubscribe !== 'function') throw new TypeError('Gaze subscription must return an unsubscribe function');
    return this.#own(() => { dwell.clear(); unsubscribe(); });
  }
  #own(dispose) {
    let active = true;
    const release = () => { if (!active) return; active = false; this.disposers.delete(release); dispose(); };
    this.disposers.add(release);
    return release;
  }
  dispose() {
    if (this.closed) return;
    this.closed = true;
    this.gamepadButtons.clear();
    for (const dispose of [...this.disposers]) dispose();
  }
}

module.exports = { InputRouter, DEFAULT_KEYS };
