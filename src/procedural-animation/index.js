/**
 * HeavenzFire Agent 46 — Procedural Animation
 * Three.js skeletal motion layer: gait, planted-foot IK, gaze, balance and clip blending.
 *
 * Coordinate convention: character-local +Y is up, +Z is forward.
 * All public distances are world units; delta time is seconds.
 */
'use strict';

const THREE = require('three');

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const smoothstep = (a, b, x) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};
const finite = (v, name) => {
  if (!Number.isFinite(v)) throw new TypeError(name + ' must be finite');
  return v;
};
const vec3 = (v, name) => {
  const out = v && v.isVector3 ? v.clone() : new THREE.Vector3(v?.x, v?.y, v?.z);
  if (![out.x, out.y, out.z].every(Number.isFinite)) throw new TypeError(name + ' must be a finite Vector3');
  return out;
};
const worldToLocalQuaternion = (object, worldQ) => {
  const parentQ = new THREE.Quaternion();
  if (object.parent) object.parent.getWorldQuaternion(parentQ);
  return parentQ.invert().multiply(worldQ).normalize();
};

/**
 * Analytic two-bone IK. Rotates root and mid joints in world space while
 * respecting segment lengths and a pole vector. Returns reach diagnostics.
 */
function solveTwoBoneIK(root, mid, end, target, pole, options = {}) {
  if (!root || !mid || !end) throw new TypeError('root, mid and end bones are required');
  const p0 = root.getWorldPosition(new THREE.Vector3());
  const p1 = mid.getWorldPosition(new THREE.Vector3());
  const p2 = end.getWorldPosition(new THREE.Vector3());
  const goal = vec3(target, 'target');
  const polePoint = vec3(pole, 'pole');
  const l1 = p0.distanceTo(p1);
  const l2 = p1.distanceTo(p2);
  if (l1 < 1e-6 || l2 < 1e-6) throw new RangeError('IK segment lengths must be non-zero');

  const delta = goal.clone().sub(p0);
  const requestedDistance = delta.length();
  const direction = requestedDistance > 1e-8 ? delta.multiplyScalar(1 / requestedDistance) : new THREE.Vector3(0, -1, 0);
  const minReach = Math.abs(l1 - l2) + (options.minReachEpsilon ?? 1e-5);
  const maxReach = l1 + l2 - (options.maxReachEpsilon ?? 1e-5);
  const distance = clamp(requestedDistance, minReach, maxReach);
  const clampedGoal = p0.clone().addScaledVector(direction, distance);

  // Project pole direction onto the plane perpendicular to the root-goal axis.
  let bend = polePoint.clone().sub(p0);
  bend.addScaledVector(direction, -bend.dot(direction));
  if (bend.lengthSq() < 1e-10) {
    const fallback = Math.abs(direction.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
    bend = fallback.addScaledVector(direction, -fallback.dot(direction));
  }
  bend.normalize();

  const along = (l1 * l1 + distance * distance - l2 * l2) / (2 * distance);
  const height = Math.sqrt(Math.max(0, l1 * l1 - along * along));
  const desiredMid = p0.clone().addScaledVector(direction, along).addScaledVector(bend, height);

  const currentUpper = p1.clone().sub(p0).normalize();
  const desiredUpper = desiredMid.clone().sub(p0).normalize();
  const rootWorldQ = root.getWorldQuaternion(new THREE.Quaternion());
  const deltaRoot = new THREE.Quaternion().setFromUnitVectors(currentUpper, desiredUpper);
  rootWorldQ.premultiply(deltaRoot);
  root.quaternion.copy(worldToLocalQuaternion(root, rootWorldQ));
  root.updateMatrixWorld(true);

  const updatedMid = mid.getWorldPosition(new THREE.Vector3());
  const updatedEnd = end.getWorldPosition(new THREE.Vector3());
  const currentLower = updatedEnd.sub(updatedMid).normalize();
  const desiredLower = clampedGoal.clone().sub(desiredMid).normalize();
  const midWorldQ = mid.getWorldQuaternion(new THREE.Quaternion());
  midWorldQ.premultiply(new THREE.Quaternion().setFromUnitVectors(currentLower, desiredLower));
  mid.quaternion.copy(worldToLocalQuaternion(mid, midWorldQ));
  root.updateMatrixWorld(true);

  return {
    requestedDistance,
    solvedDistance: distance,
    reachRatio: requestedDistance > 1e-8 ? distance / requestedDistance : 1,
    clamped: Math.abs(requestedDistance - distance) > 1e-5,
    endPosition: end.getWorldPosition(new THREE.Vector3())
  };
}

class FootPlant {
  constructor() {
    this.planted = false;
    this.anchor = new THREE.Vector3();
    this.previousPhase = 0;
  }
  update(phase, stanceFraction, predictedPlant, swingTarget) {
    const inStance = phase < stanceFraction;
    if (inStance && !this.planted) {
      this.anchor.copy(predictedPlant);
      this.planted = true;
    } else if (!inStance) {
      this.planted = false;
    }
    this.previousPhase = phase;
    return this.planted ? this.anchor.clone() : swingTarget.clone();
  }
}

class ProceduralAnimationController {
  constructor({ root, bones, mixer = null, clips = [], config = {} }) {
    if (!root || !bones) throw new TypeError('root and bones are required');
    this.root = root;
    this.bones = bones;
    this.mixer = mixer || (clips.length ? new THREE.AnimationMixer(root) : null);
    this.actions = new Map();
    this.config = {
      strideLength: 0.62,
      cadence: 1.8,
      stanceFraction: 0.62,
      footLift: 0.13,
      footGroundOffset: 0.08,
      hipWidth: 0.18,
      legLength: 0.9,
      proceduralWeight: 1,
      maxPelvisShift: 0.045,
      balanceGain: 0.18,
      gazeResponse: 8,
      gazeYawLimit: Math.PI / 3,
      gazePitchLimit: Math.PI / 5,
      ...config
    };
    this.phase = 0;
    this.speed = 0;
    this._wasMoving = false;
    this.heading = 0;
    this.gazeTarget = null;
    this.gaze = new THREE.Vector3(0, 1.55, 2);
    this.leftPlant = new FootPlant();
    this.rightPlant = new FootPlant();
    this.lastBalance = { x: 0, z: 0, appliedOffset: new THREE.Vector3(), supportMargin: 0 };
    for (const clip of clips) this.registerClip(clip);
    this._validateConfig();
    this._validateRig();
  }

  _validateConfig() {
    const positive = ['strideLength', 'cadence', 'hipWidth', 'gazeResponse'];
    for (const key of positive) {
      if (!Number.isFinite(this.config[key]) || this.config[key] <= 0) {
        throw new RangeError(key + ' must be a finite positive number');
      }
    }
    const nonNegative = ['footLift', 'footGroundOffset', 'maxPelvisShift', 'balanceGain'];
    for (const key of nonNegative) {
      if (!Number.isFinite(this.config[key]) || this.config[key] < 0) {
        throw new RangeError(key + ' must be a finite non-negative number');
      }
    }
    if (!Number.isFinite(this.config.stanceFraction) ||
        this.config.stanceFraction <= 0 || this.config.stanceFraction >= 1) {
      throw new RangeError('stanceFraction must be between 0 and 1');
    }
    if (!Number.isFinite(this.config.proceduralWeight) ||
        this.config.proceduralWeight < 0 || this.config.proceduralWeight > 1) {
      throw new RangeError('proceduralWeight must be between 0 and 1');
    }
    for (const key of ['gazeYawLimit', 'gazePitchLimit']) {
      if (!Number.isFinite(this.config[key]) || this.config[key] < 0 || this.config[key] > Math.PI) {
        throw new RangeError(key + ' must be between 0 and PI');
      }
    }
    if (this.config.groundHeight !== undefined) finite(this.config.groundHeight, 'groundHeight');
  }

  _validateRig() {
    const required = ['hips', 'leftUpperLeg', 'leftLowerLeg', 'leftFoot', 'rightUpperLeg', 'rightLowerLeg', 'rightFoot'];
    const missing = required.filter(k => !this.bones[k]);
    if (missing.length) throw new Error('Missing required rig bones: ' + missing.join(', '));
  }

  registerClip(clip) {
    if (!this.mixer || !clip || !clip.name) throw new TypeError('A mixer and named AnimationClip are required');
    this.actions.set(clip.name, this.mixer.clipAction(clip));
    return this;
  }

  playClip(name, { fade = 0.25, loop = THREE.LoopRepeat } = {}) {
    const next = this.actions.get(name);
    if (!next) throw new RangeError('Unknown authored clip: ' + name);
    next.reset().setLoop(loop).setEffectiveWeight(1).play();
    for (const [key, action] of this.actions) {
      if (key !== name && action.isRunning()) action.crossFadeTo(next, Math.max(0, fade), false);
    }
    return next;
  }

  setLocomotion({ speed = this.speed, heading = this.heading } = {}) {
    this.speed = Math.max(0, finite(speed, 'speed'));
    this.heading = finite(heading, 'heading');
  }

  setGazeTarget(target) {
    this.gazeTarget = target == null ? null : vec3(target, 'gazeTarget');
  }

  _frame() {
    const forward = new THREE.Vector3(Math.sin(this.heading), 0, Math.cos(this.heading));
    const right = new THREE.Vector3(forward.z, 0, -forward.x);
    return { forward, right };
  }

  _footTrajectory(side, phase, frame, rootPosition) {
    const c = this.config;
    const lateral = side === 'left' ? -c.hipWidth : c.hipWidth;
    const stance = phase < c.stanceFraction;
    const localPhase = stance
      ? phase / c.stanceFraction
      : (phase - c.stanceFraction) / (1 - c.stanceFraction);
    const hip = rootPosition.clone().addScaledVector(frame.right, lateral);
    // During stance the touchdown point is fixed ahead of the pelvis. During
    // swing the foot travels from behind to ahead along a smooth half-stride.
    const foot = stance
      ? hip.clone().addScaledVector(frame.forward, 0.5 * c.strideLength)
      : hip.clone().addScaledVector(frame.forward, (localPhase - 0.5) * c.strideLength);
    foot.y = (c.groundHeight ?? 0) + c.footGroundOffset
      + (stance ? 0 : c.footLift * Math.sin(Math.PI * localPhase));
    return { foot, stance, localPhase };
  }

  _solveFoot(side, phase, frame, rootPosition, dt) {
    const upper = this.bones[side + 'UpperLeg'];
    const lower = this.bones[side + 'LowerLeg'];
    const footBone = this.bones[side + 'Foot'];
    const trajectory = this._footTrajectory(side, phase, frame, rootPosition);
    const plant = side === 'left' ? this.leftPlant : this.rightPlant;
    const groundY = this.config.groundHeight ?? 0;
    const predicted = trajectory.foot.clone();
    predicted.y = groundY + this.config.footGroundOffset;
    const target = plant.update(phase, this.config.stanceFraction, predicted, trajectory.foot);
    const pole = rootPosition.clone().addScaledVector(frame.right, side === 'left' ? -0.65 : 0.65)
      .add(new THREE.Vector3(0, 0.1, 0));
    const weight = clamp(this.config.proceduralWeight, 0, 1);
    if (weight <= 0) return { side, planted: plant.planted, target, ik: null };
    const upperBefore = upper.quaternion.clone();
    const lowerBefore = lower.quaternion.clone();
    const result = solveTwoBoneIK(upper, lower, footBone, target, pole);
    // Preserve authored animation as the base pose and blend toward the IK solution.
    const solvedUpper = upper.quaternion.clone();
    const solvedLower = lower.quaternion.clone();
    upper.quaternion.copy(upperBefore).slerp(solvedUpper, weight);
    lower.quaternion.copy(lowerBefore).slerp(solvedLower, weight);
    upper.updateMatrixWorld(true);
    result.endPosition = footBone.getWorldPosition(new THREE.Vector3());
    result.residual = result.endPosition.distanceTo(target);
    return { side, planted: plant.planted, target, ik: result };
  }

  _updateGaze(dt) {
    if (!this.gazeTarget) return;
    const alpha = 1 - Math.exp(-this.config.gazeResponse * dt);
    const desired = this.gazeTarget.clone();
    this.gaze.lerp(desired, alpha);
    const head = this.bones.head;
    const neck = this.bones.neck;
    const leftEye = this.bones.leftEye;
    const rightEye = this.bones.rightEye;
    if (!head && !neck && !leftEye && !rightEye) return;
    const origin = (head || neck || this.root).getWorldPosition(new THREE.Vector3());
    const direction = this.gaze.clone().sub(origin).normalize();
    const localForward = new THREE.Vector3(0, 0, 1);
    const desiredWorld = new THREE.Quaternion().setFromUnitVectors(localForward, direction);
    const yaw = clamp(Math.atan2(direction.x, direction.z), -this.config.gazeYawLimit, this.config.gazeYawLimit);
    const pitch = clamp(-Math.asin(clamp(direction.y, -1, 1)), -this.config.gazePitchLimit, this.config.gazePitchLimit);
    const limited = new THREE.Quaternion().setFromEuler(new THREE.Euler(pitch, yaw, 0, 'YXZ'));
    if (neck) {
      const q = worldToLocalQuaternion(neck, desiredWorld);
      neck.quaternion.slerp(q, alpha * 0.35);
    }
    if (head) {
      const q = worldToLocalQuaternion(head, limited);
      head.quaternion.slerp(q, alpha * 0.65);
    }
    // Eye bones are optional; their smaller correction keeps gaze legible
    // without forcing a particular eye-rig topology.
    for (const eye of [leftEye, rightEye]) {
      if (!eye) continue;
      const q = worldToLocalQuaternion(eye, desiredWorld);
      eye.quaternion.slerp(q, alpha * 0.45);
    }
  }

  _updateBalance(frame, rootPosition, left, right) {
    const support = [];
    if (left.planted) support.push(left.target);
    if (right.planted) support.push(right.target);
    const com = rootPosition.clone().add(this.config.centerOfMassOffset
      ? vec3(this.config.centerOfMassOffset, 'centerOfMassOffset') : new THREE.Vector3(0, 0.9, 0));
    const supportCenter = support.length
      ? support.reduce((sum, p) => sum.add(p), new THREE.Vector3()).multiplyScalar(1 / support.length)
      : rootPosition.clone();
    const error = supportCenter.clone().sub(com);
    const x = clamp(error.dot(frame.right) * this.config.balanceGain,
      -this.config.maxPelvisShift, this.config.maxPelvisShift);
    const z = clamp(error.dot(frame.forward) * this.config.balanceGain,
      -this.config.maxPelvisShift, this.config.maxPelvisShift);
    const hips = this.bones.hips;
    const appliedOffset = new THREE.Vector3();
    if (hips) {
      const weight = clamp(this.config.proceduralWeight, 0, 1);
      const worldCorrection = frame.right.clone().multiplyScalar(x)
        .addScaledVector(frame.forward, z);
      const parentQ = new THREE.Quaternion();
      if (hips.parent) hips.parent.getWorldQuaternion(parentQ);
      appliedOffset.copy(worldCorrection.applyQuaternion(parentQ.invert()).multiplyScalar(weight));
      hips.position.add(appliedOffset);
    }
    this.lastBalance = {
      x, z, appliedOffset,
      supportMargin: support.length ? Math.max(0, this.config.hipWidth - Math.abs(error.dot(frame.right))) : 0,
      supportContacts: support.length
    };
    return this.lastBalance;
  }

  update(dt, options = {}) {
    finite(dt, 'dt');
    if (dt < 0 || dt > 0.25) throw new RangeError('dt must be in [0, 0.25] seconds');
    if (options.speed !== undefined || options.heading !== undefined) this.setLocomotion(options);
    if (options.gazeTarget !== undefined) this.setGazeTarget(options.gazeTarget);
    // Remove last frame's procedural pelvis offset before the authored mixer
    // evaluates, then apply this frame's correction on top of the new clip pose.
    if (this.bones.hips && this.lastBalance.appliedOffset) {
      this.bones.hips.position.sub(this.lastBalance.appliedOffset);
    }
    if (this.mixer) this.mixer.update(dt);

    const moving = this.speed > 1e-4;
    if (!moving && this._wasMoving) {
      // Settle both feet into the double-support portion instead of freezing a
      // leg halfway through swing when locomotion stops.
      this.phase = Math.min(0.1, this.config.stanceFraction * 0.25);
      this.leftPlant.planted = false;
      this.rightPlant.planted = false;
    }
    this._wasMoving = moving;
    const cadence = this.config.cadence * (moving ? clamp(this.speed, 0.15, 1.8) : 0);
    this.phase = (this.phase + dt * cadence) % 1;
    const rootPosition = this.root.getWorldPosition(new THREE.Vector3());
    const frame = this._frame();
    const leftPhase = this.phase;
    const rightPhase = (this.phase + 0.5) % 1;
    const left = this._solveFoot('left', leftPhase, frame, rootPosition, dt);
    const right = this._solveFoot('right', rightPhase, frame, rootPosition, dt);
    const balance = this._updateBalance(frame, rootPosition, left, right);
    this._updateGaze(dt);
    this.root.updateMatrixWorld(true);

    return {
      phase: this.phase,
      cadence,
      speed: this.speed,
      feet: { left, right },
      balance,
      gaze: this.gaze.clone()
    };
  }
}

module.exports = { ProceduralAnimationController, FootPlant, solveTwoBoneIK };
