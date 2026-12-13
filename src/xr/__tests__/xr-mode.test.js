'use strict';

const { GuardianBoundary, ComfortLocomotion, XRInputTracker, XRSessionManager,
  DesktopFallbackController, applyDeadzone } = require('..');

describe('XR mode safety and lifecycle', () => {
  test('reports unsupported WebXR without throwing or requesting a session', async () => {
    const manager = new XRSessionManager({ navigatorRef: {} });
    await expect(manager.start()).resolves.toBeNull();
    expect(manager.state).toBe('fallback');
  });

  test('requests optional features only from the configured allowlist and ends once', async () => {
    const listeners = new Map();
    const events = [];
    const session = {
      addEventListener: (name, fn) => listeners.set(name, fn),
      removeEventListener: (name) => listeners.delete(name),
      end: async () => { const fn = listeners.get('end'); if (fn) fn(); },
      inputSources: [],
    };
    let init;
    const manager = new XRSessionManager({
      navigatorRef: { xr: { isSessionSupported: async () => true,
        requestSession: async (_mode, options) => { init = options; return session; } } },
      optionalFeatures: ['hand-tracking'],
      onEvent: (event) => events.push(event),
    });
    await manager.start({ sessionInit: { optionalFeatures: ['hand-tracking', 'unlisted-feature'] } });
    expect(init.optionalFeatures).toEqual(['hand-tracking']);
    await manager.end();
    expect(manager.state).toBe('idle');
    expect(events.filter((event) => event.type === 'session-ended')).toHaveLength(1);
  });

  test('guardian detects edge proximity and constrains a rig position', () => {
    const guardian = new GuardianBoundary({ margin: 0.25 });
    expect(guardian.updateFromReferenceSpace({ boundsGeometry: [
      { x: -2, z: -2 }, { x: 2, z: -2 }, { x: 2, z: 2 }, { x: -2, z: 2 },
    ] })).toBe(true);
    expect(guardian.evaluate({ x: 0, z: 0 }).warning).toBe(false);
    expect(guardian.evaluate({ x: 1.9, z: 0 }).warning).toBe(true);
    const result = guardian.constrain({ x: 2.4, z: 0 });
    expect(result.constrained).toBe(true);
    expect(guardian.contains(result.position)).toBe(true);
  });

  test('locomotion clamps frame delta, applies deadzone and respects guardian', () => {
    const rig = { position: { x: 0, z: 0 }, rotation: { y: 0 } };
    const guardian = new GuardianBoundary({ margin: 0.1 });
    guardian.updateFromReferenceSpace({ boundsGeometry: [
      { x: -1, z: -1 }, { x: 1, z: -1 }, { x: 1, z: 1 }, { x: -1, z: 1 },
    ] });
    const locomotion = new ComfortLocomotion({ rig, guardian, moveSpeed: 2 });
    const result = locomotion.update({ deltaSeconds: 1, axes: [0, -1, 0] });
    expect(result.moved).toBe(true);
    expect(rig.position.z).toBeGreaterThan(-1);
    expect(applyDeadzone(0.1, 0.16)).toBe(0);
  });

  test('locomotion fails closed when the guardian cannot find a safe inset', () => {
    const rig = { position: { x: 0, z: 0 }, rotation: { y: 0 } };
    const guardian = new GuardianBoundary({ margin: 3 });
    guardian.updateFromReferenceSpace({ boundsGeometry: [
      { x: -1, z: -1 }, { x: 1, z: -1 }, { x: 1, z: 1 }, { x: -1, z: 1 },
    ] });
    const locomotion = new ComfortLocomotion({ rig, guardian, moveSpeed: 2 });
    const result = locomotion.update({ deltaSeconds: 0.05, axes: [0, -1, 0] });
    expect(result.moved).toBe(false);
    expect(rig.position).toEqual({ x: 0, z: 0 });
  });

  test('diagonal locomotion does not exceed the configured speed budget', () => {
    const rig = { position: { x: 0, z: 0 }, rotation: { y: 0 } };
    const locomotion = new ComfortLocomotion({ rig, moveSpeed: 2, vignette: false });
    locomotion.update({ deltaSeconds: 0.05, axes: [1, -1, 0] });
    expect(Math.hypot(rig.position.x, rig.position.z)).toBeCloseTo(0.1, 8);
  });

  test('input tracker keeps two same-handed sources distinct and removes listeners', () => {
    const events = [];
    const listeners = new Map();
    const makeSource = () => ({ handedness: 'left', targetRayMode: 'tracked-pointer',
      profiles: ['test-profile'], gamepad: { axes: [0.2, -0.5], buttons: [] } });
    const sourceA = makeSource(), sourceB = makeSource();
    const session = { inputSources: [sourceA, sourceB],
      addEventListener: (name, fn) => listeners.set(name, fn),
      removeEventListener: (name) => listeners.delete(name) };
    const tracker = new XRInputTracker({ onEvent: (event) => events.push(event) });
    tracker.attach(session);
    expect(tracker.sample(null, null)).toHaveLength(2);
    listeners.get('select')({ inputSource: sourceA });
    expect(events.some((event) => event.type === 'select')).toBe(true);
    tracker.detach();
    expect(listeners.size).toBe(0);
  });

  test('desktop fallback binds and removes keyboard listeners', async () => {
    const handlers = new Map();
    const target = { addEventListener: (n, f) => handlers.set(n, f),
      removeEventListener: (n) => handlers.delete(n), document: { addEventListener() {}, removeEventListener() {} } };
    const rig = { position: { x: 0, z: 0 }, rotation: { y: 0 } };
    const desktop = new DesktopFallbackController({ rig, target });
    await desktop.activate();
    handlers.get('keydown')({ code: 'KeyW', target: { tagName: 'BODY' } });
    expect(desktop.update(0.05).moved).toBe(true);
    desktop.deactivate();
    expect(handlers.size).toBe(0);
  });
});
