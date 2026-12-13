'use strict';

const EDITABLE = new Set(['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON']);

class DesktopFallbackController {
  constructor({ rig, camera = null, moveSpeed = 3, lookSpeed = 0.0025, target = null } = {}) {
    if (!rig || !rig.position) throw new TypeError('A rig with a position is required');
    this.rig = rig;
    this.camera = camera;
    this.moveSpeed = moveSpeed;
    this.lookSpeed = lookSpeed;
    this.target = target || (typeof window !== 'undefined' ? window : null);
    this.keys = new Set();
    this.pointerLocked = false;
    this.active = false;
    this._onKeyDown = (event) => {
      if (EDITABLE.has(event.target && event.target.tagName)) return;
      if (['KeyW', 'KeyA', 'KeyS', 'KeyD', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(event.code)) {
        this.keys.add(event.code);
        if (event.code.startsWith('Arrow')) event.preventDefault();
      }
    };
    this._onKeyUp = (event) => this.keys.delete(event.code);
    this._onBlur = () => this.keys.clear();
    this._onMouseMove = (event) => {
      if (!this.active || !this.pointerLocked || !this.rig.rotation) return;
      this.rig.rotation.y -= event.movementX * this.lookSpeed;
      if (this.camera && this.camera.rotation) {
        this.camera.rotation.x = Math.max(-Math.PI / 2, Math.min(Math.PI / 2,
          this.camera.rotation.x - event.movementY * this.lookSpeed));
      }
    };
    this._onPointerLock = () => {
      this.pointerLocked = Boolean(this.target && this.target.document &&
        this.target.document.pointerLockElement);
    };
  }

  async activate() {
    if (this.active || !this.target) return;
    this.active = true;
    this.target.addEventListener('keydown', this._onKeyDown);
    this.target.addEventListener('keyup', this._onKeyUp);
    this.target.addEventListener('blur', this._onBlur);
    this.target.addEventListener('mousemove', this._onMouseMove);
    if (this.target.document) this.target.document.addEventListener('pointerlockchange', this._onPointerLock);
  }

  requestPointerLock(element) {
    if (!element || typeof element.requestPointerLock !== 'function') return false;
    element.requestPointerLock();
    return true;
  }

  update(deltaSeconds) {
    if (!this.active) return { moved: false };
    const dt = Math.max(0, Math.min(Number(deltaSeconds) || 0, 0.05));
    const x = Number(this.keys.has('KeyD') || this.keys.has('ArrowRight')) -
      Number(this.keys.has('KeyA') || this.keys.has('ArrowLeft'));
    const z = Number(this.keys.has('KeyS') || this.keys.has('ArrowDown')) -
      Number(this.keys.has('KeyW') || this.keys.has('ArrowUp'));
    const yaw = this.rig.rotation && Number(this.rig.rotation.y) || 0;
    const dx = (x * Math.cos(yaw) - z * Math.sin(yaw)) * this.moveSpeed * dt;
    const dz = (x * Math.sin(yaw) + z * Math.cos(yaw)) * this.moveSpeed * dt;
    this.rig.position.x += dx;
    this.rig.position.z += dz;
    return { moved: Math.abs(dx) + Math.abs(dz) > 0, position: { x: this.rig.position.x, z: this.rig.position.z } };
  }

  deactivate() {
    if (!this.active) return;
    this.active = false;
    this.keys.clear();
    this.target.removeEventListener('keydown', this._onKeyDown);
    this.target.removeEventListener('keyup', this._onKeyUp);
    this.target.removeEventListener('blur', this._onBlur);
    this.target.removeEventListener('mousemove', this._onMouseMove);
    if (this.target.document) this.target.document.removeEventListener('pointerlockchange', this._onPointerLock);
    this.pointerLocked = false;
  }
}

module.exports = { DesktopFallbackController };
