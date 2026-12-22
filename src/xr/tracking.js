'use strict';

const HAND_JOINTS = Object.freeze([
  'wrist', 'thumb-metacarpal', 'thumb-phalanx-proximal', 'thumb-phalanx-distal', 'thumb-tip',
  'index-finger-metacarpal', 'index-finger-phalanx-proximal', 'index-finger-phalanx-intermediate',
  'index-finger-phalanx-distal', 'index-finger-tip', 'middle-finger-metacarpal',
  'middle-finger-phalanx-proximal', 'middle-finger-phalanx-intermediate',
  'middle-finger-phalanx-distal', 'middle-finger-tip', 'ring-finger-metacarpal',
  'ring-finger-phalanx-proximal', 'ring-finger-phalanx-intermediate', 'ring-finger-phalanx-distal',
  'ring-finger-tip', 'pinky-finger-metacarpal', 'pinky-finger-phalanx-proximal',
  'pinky-finger-phalanx-intermediate', 'pinky-finger-phalanx-distal', 'pinky-finger-tip',
]);

/** Normalized, privacy-preserving view of XRInputSource objects. */
class XRInputTracker {
  constructor({ onEvent = null } = {}) {
    this.onEvent = typeof onEvent === 'function' ? onEvent : () => {};
    this.sources = new Map();
    this.session = null;
    this._handlers = null;
    this._sourceIds = new WeakMap();
    this._nextSourceId = 1;
  }

  attach(session) {
    this.detach();
    if (!session || typeof session.addEventListener !== 'function') return false;
    this.session = session;
    this._handlers = {
      change: (event) => {
        for (const source of event.removed || []) this._remove(source);
        for (const source of event.added || []) this._add(source);
      },
      select: (event) => this._emitAction('select', event.inputSource),
      selectstart: (event) => this._emitAction('selectstart', event.inputSource),
      selectend: (event) => this._emitAction('selectend', event.inputSource),
      squeeze: (event) => this._emitAction('squeeze', event.inputSource),
      squeezestart: (event) => this._emitAction('squeezestart', event.inputSource),
      squeezeend: (event) => this._emitAction('squeezeend', event.inputSource),
    };
    session.addEventListener('inputsourceschange', this._handlers.change);
    for (const name of ['select', 'selectstart', 'selectend', 'squeeze', 'squeezestart', 'squeezeend']) {
      session.addEventListener(name, this._handlers[name]);
    }
    for (const source of session.inputSources || []) this._add(source);
    return true;
  }

  _key(source) {
    if (!this._sourceIds.has(source)) this._sourceIds.set(source, this._nextSourceId++);
    return `input:${this._sourceIds.get(source)}`;
  }

  _add(source) {
    const id = this._key(source);
    this.sources.set(id, source);
    this.onEvent({ type: 'connected', id, handedness: source.handedness || 'none',
      targetRayMode: source.targetRayMode || 'unknown', profiles: [...(source.profiles || [])],
      hasHand: Boolean(source.hand), hasGamepad: Boolean(source.gamepad) });
  }

  _remove(source) {
    for (const [id, current] of this.sources) {
      if (current === source) {
        this.sources.delete(id);
        this.onEvent({ type: 'disconnected', id });
        break;
      }
    }
  }

  _emitAction(type, source) {
    this.onEvent({ type, handedness: source && source.handedness || 'none',
      targetRayMode: source && source.targetRayMode || 'unknown' });
  }

  sample(frame, referenceSpace) {
    const samples = [];
    for (const [id, source] of this.sources) {
      const gamepad = source.gamepad;
      const axes = gamepad ? Array.from(gamepad.axes || [], (v) => Number.isFinite(v) ? v : 0) : [];
      const buttons = gamepad ? Array.from(gamepad.buttons || [], (b) => ({
        value: Number.isFinite(b.value) ? b.value : 0, pressed: Boolean(b.pressed), touched: Boolean(b.touched),
      })) : [];
      const joints = {};
      if (source.hand && frame && referenceSpace && typeof frame.getJointPose === 'function') {
        for (const name of HAND_JOINTS) {
          const joint = source.hand.get(name);
          if (!joint) continue;
          const pose = frame.getJointPose(joint, referenceSpace);
          if (pose && pose.transform) {
            const p = pose.transform.position;
            joints[name] = { x: p.x, y: p.y, z: p.z, radius: Number.isFinite(pose.radius) ? pose.radius : null };
          }
        }
      }
      samples.push({ id, handedness: source.handedness || 'none',
        targetRayMode: source.targetRayMode || 'unknown', axes, buttons, joints });
    }
    return samples;
  }

  detach() {
    if (this.session && this._handlers) {
      this.session.removeEventListener('inputsourceschange', this._handlers.change);
      for (const name of ['select', 'selectstart', 'selectend', 'squeeze', 'squeezestart', 'squeezeend']) {
        this.session.removeEventListener(name, this._handlers[name]);
      }
    }
    this.sources.clear();
    this.session = null;
    this._handlers = null;
  }
}

module.exports = { XRInputTracker, HAND_JOINTS };
