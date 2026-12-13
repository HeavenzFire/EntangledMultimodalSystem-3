'use strict';

const { XRSessionManager } = require('./session-manager');
const { XRInputTracker, HAND_JOINTS } = require('./tracking');
const { GuardianBoundary } = require('./guardian');
const { ComfortLocomotion } = require('./locomotion');
const { DesktopFallbackController } = require('./desktop-fallback');

/**
 * Facade for an XR-enabled Three.js application.
 * Construct after renderer/canvas creation; call enter() from a user gesture.
 */
function createXRMode(options = {}) {
  const desktop = options.desktopFallback || new DesktopFallbackController({
    rig: options.rig, camera: options.camera, target: options.eventTarget,
  });
  const guardian = options.guardian || new GuardianBoundary({ onChange: options.onGuardianChange });
  const tracker = options.tracker || new XRInputTracker({ onEvent: options.onInputEvent });
  const locomotion = options.locomotion || (options.rig
    ? new ComfortLocomotion({ rig: options.rig, camera: options.camera, guardian,
      onVignette: options.onVignette })
    : null);
  const manager = new XRSessionManager({
    navigatorRef: options.navigatorRef,
    renderer: options.renderer,
    fallback: desktop,
    onEvent: (event) => {
      if (event.type === 'session-started' && manager.session) tracker.attach(manager.session);
      if (event.type === 'session-ended' || event.type === 'disposed') tracker.detach();
      if (typeof options.onSessionEvent === 'function') options.onSessionEvent(event);
    },
  });
  return {
    manager, desktop, guardian, tracker, locomotion,
    detectSupport: (mode) => manager.detectSupport(mode),
    enter: (config) => manager.start(config),
    exit: () => manager.end(),
    sampleInputs: (frame, referenceSpace) => tracker.sample(frame, referenceSpace),
    updateGuardian: (referenceSpace) => guardian.updateFromReferenceSpace(referenceSpace),
    dispose: () => { tracker.detach(); desktop.deactivate(); manager.dispose(); },
  };
}

module.exports = {
  createXRMode, XRSessionManager, XRInputTracker, HAND_JOINTS,
  GuardianBoundary, ComfortLocomotion, DesktopFallbackController,
};
