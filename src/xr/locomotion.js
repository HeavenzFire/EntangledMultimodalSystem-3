'use strict';

function clamp(value, min, max) { return Math.max(min, Math.min(max, value)); }
function applyDeadzone(value, deadzone) {
  const magnitude = Math.abs(value);
  if (!Number.isFinite(value) || magnitude <= deadzone) return 0;
  return Math.sign(value) * ((magnitude - deadzone) / (1 - deadzone));
}

/** Moves the player rig, never the tracked headset camera. */
class ComfortLocomotion {
  constructor({ rig, camera = null, guardian = null, moveSpeed = 1.4, deadzone = 0.16,
    maxDelta = 0.05, snapTurnRadians = Math.PI / 6, snapTurnCooldown = 0.28,
    vignette = true, onVignette = null } = {}) {
    if (!rig || !rig.position) throw new TypeError('A rig with a position is required');
    if (!(deadzone >= 0 && deadzone < 1)) throw new TypeError('deadzone must be in [0, 1)');
    this.rig = rig;
    this.camera = camera;
    this.guardian = guardian;
    this.moveSpeed = moveSpeed;
    this.deadzone = deadzone;
    this.maxDelta = maxDelta;
    this.snapTurnRadians = snapTurnRadians;
    this.snapTurnCooldown = snapTurnCooldown;
    this.vignetteEnabled = Boolean(vignette);
    this.onVignette = typeof onVignette === 'function' ? onVignette : () => {};
    this._turnReady = true;
    this._turnTimer = 0;
    this._lastVignette = 0;
  }

  update({ deltaSeconds, axes = [], keyboard = null, enabled = true } = {}) {
    const dt = clamp(Number.isFinite(deltaSeconds) ? deltaSeconds : 0, 0, this.maxDelta);
    if (!enabled || dt === 0) return { moved: false, turned: false, vignette: this._lastVignette };
    this._turnTimer = Math.max(0, this._turnTimer - dt);
    this._turnReady = this._turnTimer === 0;

    const horizontal = applyDeadzone(Number(axes[0] || 0), this.deadzone);
    const vertical = applyDeadzone(Number(axes[1] || 0), this.deadzone);
    const yawInput = applyDeadzone(Number(axes[2] || 0), this.deadzone);
    const keyX = keyboard ? Number(keyboard.x || 0) : 0;
    const keyZ = keyboard ? Number(keyboard.z || 0) : 0;
    let x = clamp(horizontal + keyX, -1, 1);
    let z = clamp(vertical + keyZ, -1, 1);
    const inputMagnitude = Math.hypot(x, z);
    if (inputMagnitude > 1) { x /= inputMagnitude; z /= inputMagnitude; }

    // Rig yaw defines the horizontal travel frame. Avoid passing a plain object
    // to Three.js getWorldDirection(), which requires a Vector3 implementation.
    const yaw = this.rig.rotation && Number.isFinite(this.rig.rotation.y) ? this.rig.rotation.y : 0;
    const worldX = (x * Math.cos(yaw) - z * Math.sin(yaw)) * this.moveSpeed * dt;
    const worldZ = (x * Math.sin(yaw) + z * Math.cos(yaw)) * this.moveSpeed * dt;
    const before = { x: this.rig.position.x, z: this.rig.position.z };
    const candidate = { x: before.x + worldX, z: before.z + worldZ };
    let next = candidate;
    if (this.guardian && this.guardian.available) {
      const constrained = this.guardian.constrain(candidate);
      next = constrained.blocked ? before : constrained.position;
    }
    this.rig.position.x = next.x;
    this.rig.position.z = next.z;

    const turned = yawInput !== 0 && this._turnReady;
    if (turned) {
      this.rig.rotation.y = (Number(this.rig.rotation.y) || 0) - Math.sign(yawInput) * this.snapTurnRadians;
      this._turnReady = false;
      this._turnTimer = this.snapTurnCooldown;
    }
    const moving = Math.hypot(next.x - before.x, next.z - before.z) > 1e-5;
    const vignette = this.vignetteEnabled && moving ? clamp(Math.hypot(x, z) * 0.55, 0, 0.55) : 0;
    if (vignette !== this._lastVignette) {
      this._lastVignette = vignette;
      this.onVignette({ intensity: vignette, enabled: this.vignetteEnabled });
    }
    return { moved: moving, turned, position: { x: next.x, z: next.z }, vignette };
  }

  resetComfort() {
    this._turnTimer = 0;
    this._turnReady = true;
    this._lastVignette = 0;
    this.onVignette({ intensity: 0, enabled: this.vignetteEnabled });
  }
}

module.exports = { ComfortLocomotion, applyDeadzone };
