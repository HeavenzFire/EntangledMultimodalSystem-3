'use strict';
const THREE = require('three');
const { solveTwoBoneIK, FootPlant, ProceduralAnimationController } = require('../src/procedural-animation');

function makeLeg(x = 0) {
  const root = new THREE.Bone();
  const mid = new THREE.Bone();
  const end = new THREE.Bone();
  root.position.set(x, 2, 0);
  mid.position.set(0, -0.5, 0);
  end.position.set(0, -0.5, 0);
  root.add(mid); mid.add(end);
  const scene = new THREE.Group(); scene.add(root); scene.updateMatrixWorld(true);
  return { root, mid, end, scene };
}

describe('procedural animation mathematics', () => {
  test('two-bone IK reaches a reachable target within numerical tolerance', () => {
    const leg = makeLeg();
    const target = new THREE.Vector3(0.25, 1.15, 0.1);
    const result = solveTwoBoneIK(leg.root, leg.mid, leg.end, target, new THREE.Vector3(1, 2, 0));
    const actual = leg.end.getWorldPosition(new THREE.Vector3());
    expect(actual.distanceTo(target)).toBeLessThan(1e-4);
    expect(result.clamped).toBe(false);
  });

  test('two-bone IK clamps unreachable targets instead of producing NaNs', () => {
    const leg = makeLeg();
    const result = solveTwoBoneIK(leg.root, leg.mid, leg.end,
      new THREE.Vector3(0, -10, 0), new THREE.Vector3(1, 2, 0));
    expect(result.clamped).toBe(true);
    expect(Number.isFinite(result.solvedDistance)).toBe(true);
    expect(leg.end.getWorldPosition(new THREE.Vector3()).toArray().every(Number.isFinite)).toBe(true);
  });

  test('foot plant captures a stable world anchor during stance', () => {
    const plant = new FootPlant();
    const first = new THREE.Vector3(1, 0, 2);
    const moved = new THREE.Vector3(3, 0, 2);
    expect(plant.update(0.1, 0.62, first, moved).equals(first)).toBe(true);
    expect(plant.update(0.3, 0.62, moved, moved).equals(first)).toBe(true);
    expect(plant.update(0.8, 0.62, moved, moved).equals(moved)).toBe(true);
  });

  test('controller validates required skeletal topology', () => {
    const root = new THREE.Group();
    expect(() => new ProceduralAnimationController({ root, bones: {} })).toThrow(/Missing required rig bones/);
  });

  test('controller rejects invalid gait and blend configuration', () => {
    const root = new THREE.Group();
    const bones = {
      hips: new THREE.Bone(),
      leftUpperLeg: new THREE.Bone(), leftLowerLeg: new THREE.Bone(), leftFoot: new THREE.Bone(),
      rightUpperLeg: new THREE.Bone(), rightLowerLeg: new THREE.Bone(), rightFoot: new THREE.Bone()
    };
    expect(() => new ProceduralAnimationController({
      root, bones, config: { stanceFraction: 1.2 }
    })).toThrow(/stanceFraction/);
    expect(() => new ProceduralAnimationController({
      root, bones, config: { proceduralWeight: 2 }
    })).toThrow(/proceduralWeight/);
  });

  test('authored clips can be registered and cross-faded', () => {
    const root = new THREE.Group();
    const hips = new THREE.Bone();
    hips.name = 'hips';
    root.add(hips);
    const bones = { hips };
    for (const side of ['left', 'right']) {
      const leg = makeLeg(side === 'left' ? -0.1 : 0.1);
      root.add(leg.root);
      bones[side + 'UpperLeg'] = leg.root;
      bones[side + 'LowerLeg'] = leg.mid;
      bones[side + 'Foot'] = leg.end;
    }
    root.updateMatrixWorld(true);
    const track = () => new THREE.NumberKeyframeTrack('hips.position[y]', [0, 1], [0, 0.05]);
    const idle = new THREE.AnimationClip('idle', 1, [track()]);
    const walk = new THREE.AnimationClip('walk', 1, [track()]);
    const mixer = new THREE.AnimationMixer(root);
    const controller = new ProceduralAnimationController({ root, bones, mixer, clips: [idle, walk] });
    controller.playClip('idle');
    controller.update(0.05);
    controller.playClip('walk', { fade: 0.2 });
    expect(controller.actions.get('walk').isRunning()).toBe(true);
    expect(controller.actions.get('idle').isRunning()).toBe(true);
  });

  test('controller advances phase deterministically and rejects invalid dt', () => {
    const scene = new THREE.Group();
    const bones = {};
    for (const side of ['left', 'right']) {
      const leg = makeLeg(side === 'left' ? -0.1 : 0.1);
      scene.add(leg.root);
      bones[side + 'UpperLeg'] = leg.root;
      bones[side + 'LowerLeg'] = leg.mid;
      bones[side + 'Foot'] = leg.end;
    }
    bones.hips = new THREE.Bone();
    scene.add(bones.hips);
    scene.updateMatrixWorld(true);
    const controller = new ProceduralAnimationController({ root: scene, bones });
    const a = controller.update(1 / 60, { speed: 1 });
    const b = controller.update(1 / 60, { speed: 1 });
    expect(b.phase).toBeGreaterThan(a.phase);
    const frame = { forward: new THREE.Vector3(0, 0, 1), right: new THREE.Vector3(1, 0, 0) };
    const stance = controller._footTrajectory('left', 0.1, frame, new THREE.Vector3());
    const swingStart = controller._footTrajectory('left', 0.62, frame, new THREE.Vector3());
    const swingEnd = controller._footTrajectory('left', 0.999, frame, new THREE.Vector3());
    expect(stance.foot.z).toBeCloseTo(0.31, 5);
    expect(swingStart.foot.z).toBeLessThan(0);
    expect(swingEnd.foot.z).toBeGreaterThan(0);
    expect(() => controller.update(0.5)).toThrow(/dt/);
    controller.update(1 / 60, { speed: 0 });
    const settled = controller.phase;
    controller.update(1 / 60, { speed: 0 });
    expect(controller.phase).toBe(settled);
    expect(settled).toBeLessThan(0.2);
  });
});
