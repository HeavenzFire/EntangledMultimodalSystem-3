# Agent 46 — Procedural Animation

Three.js skeletal animation layer for embodied HeavenzFire agents.

## Capabilities
- Phase-driven gait with configurable stride, cadence, stance ratio and swing lift.
- Per-foot world-space stance anchors and swing trajectories.
- Analytic two-segment IK with pole-vector control and reach clamping.
- Smoothed gaze target with bounded yaw/pitch and neck/head distribution.
- Center-of-mass support estimate and bounded pelvis correction.
- Authored clip registration and cross-fading through `THREE.AnimationMixer`.

## Rig contract
Pass a Three.js `Object3D` root and a `bones` map containing:
`hips`, `leftUpperLeg`, `leftLowerLeg`, `leftFoot`,
`rightUpperLeg`, `rightLowerLeg`, `rightFoot`.
Optional: `neck`, `head`, `leftEye`, `rightEye`. The character uses +Y up and +Z forward.
Feet are solved in world space. Configure `groundHeight` and `footGroundOffset` to match
the floor plane and ankle-to-sole distance. The host owns root translation; gait phase drives
the foot cycle but does not move the character root.

## Example
```js
const { ProceduralAnimationController } = require('./src/procedural-animation');
const motion = new ProceduralAnimationController({ root: avatar, bones, mixer, clips });
motion.playClip('idle', { fade: 0.3 });
motion.setLocomotion({ speed: 1, heading: 0 });
motion.setGazeTarget(new THREE.Vector3(0, 1.65, 2));
const frameTelemetry = motion.update(deltaSeconds);
```

## Verification
Run `npm test -- --runInBand`. The suite covers IK reach and unreachable-target stability,
stance-anchor locking, rig validation, deterministic phase advancement and timestep bounds.

## Limits / integration notes
This is a deterministic kinematic animation layer, not a full rigid-body physics solver.
The balance output is a bounded support heuristic, not a proof of dynamic stability. The host
must provide a correctly scaled humanoid skeleton, floor height, root locomotion transform,
and authored clips with compatible bone names. Procedural pose application should be scheduled
after the mixer update each frame.
