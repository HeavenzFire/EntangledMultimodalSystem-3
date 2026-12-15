"use strict";
const THREE = require("three");
class CameraRig {
  constructor(
    camera,
    {
      mode = "orbit",
      target = new THREE.Vector3(0, 1.5, 0),
      distance = 8,
      minDistance = 2,
      maxDistance = 24,
      theta = Math.PI / 4,
      phi = Math.PI / 3,
      damping = 10,
      followOffset = new THREE.Vector3(0, 2.2, 5),
    } = {}
  ) {
    if (!camera?.isCamera)
      throw new TypeError("CameraRig requires a THREE camera");
    if (!["orbit", "follow"].includes(mode))
      throw new RangeError("mode must be orbit or follow");
    if (
      ![distance, minDistance, maxDistance, theta, phi, damping].every(
        Number.isFinite
      ) ||
      minDistance <= 0 ||
      maxDistance < minDistance ||
      damping < 0
    )
      throw new RangeError(
        "Camera parameters must be finite with valid distance bounds and non-negative damping"
      );
    this.camera = camera;
    this.mode = mode;
    this.target = target.clone();
    this.minDistance = minDistance;
    this.maxDistance = maxDistance;
    this.distance = THREE.MathUtils.clamp(distance, minDistance, maxDistance);
    this.theta = theta;
    this.phi = THREE.MathUtils.clamp(phi, 0.05, Math.PI - 0.05);
    this.damping = damping;
    this.followOffset = followOffset.clone();
    this.followTarget = null;
    this._desired = new THREE.Vector3();
    this._spherical = new THREE.Spherical();
    this.update(0);
  }
  setMode(mode) {
    if (!["orbit", "follow"].includes(mode))
      throw new RangeError("mode must be orbit or follow");
    if (mode === "follow" && !this.followTarget)
      throw new Error("follow mode requires a target");
    this.mode = mode;
  }
  setFollowTarget(target) {
    if (!target?.isObject3D)
      throw new TypeError("follow target must be a THREE.Object3D");
    this.followTarget = target;
  }
  setOrbit({
    theta = this.theta,
    phi = this.phi,
    distance = this.distance,
  } = {}) {
    if (![theta, phi, distance].every(Number.isFinite))
      throw new RangeError("orbit parameters must be finite");
    this.theta = theta;
    this.phi = THREE.MathUtils.clamp(phi, 0.05, Math.PI - 0.05);
    this.distance = THREE.MathUtils.clamp(
      distance,
      this.minDistance,
      this.maxDistance
    );
    this.mode = "orbit";
  }
  update(deltaSeconds) {
    if (!Number.isFinite(deltaSeconds) || deltaSeconds < 0)
      throw new RangeError("camera delta must be finite and non-negative");
    const dt = Math.min(deltaSeconds, 0.25);
    if (this.mode === "follow") {
      if (!this.followTarget) throw new Error("follow mode lost its target");
      this.followTarget.getWorldPosition(this._desired).add(this.followOffset);
      const alpha = this.damping === 0 ? 1 : 1 - Math.exp(-this.damping * dt);
      this.camera.position.lerp(this._desired, alpha);
      this.followTarget.getWorldPosition(this.target);
    } else {
      this._spherical.set(this.distance, this.phi, this.theta);
      this._desired
        .copy(this.target)
        .add(new THREE.Vector3().setFromSpherical(this._spherical));
      this.camera.position.copy(this._desired);
    }
    this.camera.lookAt(this.target);
  }
}
module.exports = { CameraRig };