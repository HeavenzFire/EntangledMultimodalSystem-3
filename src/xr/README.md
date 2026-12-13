# XR Mode

A browser-native WebXR subsystem for Three.js applications. It does not require a hosted service and does not collect, persist, or transmit tracking data.

## Modules

- `session-manager.js`: capability detection, explicit session entry, allowlisted optional features, lifecycle and teardown.
- `tracking.js`: controller/hand input source hooks and per-frame snapshots. Tracking values remain in memory and are returned to the caller.
- `guardian.js`: best-effort boundary geometry support, proximity warnings, and app-rig movement constraints.
- `locomotion.js`: bounded-delta smooth locomotion, deadzone, snap turning, and a vignette intensity callback.
- `desktop-fallback.js`: keyboard locomotion and opt-in pointer-lock look controls.
- `index.js`: facade wiring the modules together.

## Integration

Create a rig/group containing the XR camera, and pass the Three.js renderer and rig:

```js
const { createXRMode } = require('./src/xr');

const xr = createXRMode({
  renderer,
  rig: playerRig,
  camera,
  onSessionEvent: (event) => console.info(event.type, event.state),
  onGuardianChange: (state) => guardianOverlay.setState(state),
  onVignette: ({ intensity }) => comfortOverlay.setIntensity(intensity),
});

// Call directly from a click/tap handler. Do not defer to an effect/timer.
enterVrButton.addEventListener('click', () => {
  xr.enter({ mode: 'immersive-vr' }).catch(reportXrError);
});

// In the application's animation loop:
function updateXR(deltaSeconds, frame, referenceSpace, controllerAxes) {
  xr.updateGuardian(referenceSpace);
  xr.locomotion?.update({ deltaSeconds, axes: controllerAxes });
  const inputs = xr.sampleInputs(frame, referenceSpace);
  consumeInputs(inputs);
}

// On application shutdown:
xr.dispose();
```

For a Three.js renderer, ensure the canvas is attached and `renderer.xr.enabled` is managed by the session manager. The renderer owns the XR animation loop; do not run a second requestAnimationFrame loop while presenting.

## Safety and platform limits

- WebXR is normally restricted to secure contexts (HTTPS or localhost). Support queries are advisory; session creation can still fail because of browser policy, device state, permissions, or user cancellation.
- The browser must receive `requestSession()` from a direct user activation.
- Optional features are allowlisted. The default list requests bounded-floor, hand-tracking, and layers only when supported by the user agent.
- `boundsGeometry` is not universally available and is not guaranteed to represent a complete physical room boundary. Guardian support is reported unavailable when the browser exposes no bounded reference space. It never replaces the headset vendor's guardian.
- Hand joint poses are sampled only when the caller supplies the active XRFrame and reference space. No hand imagery, audio, video, or identity data is stored.
- Comfort locomotion moves the player rig, not the tracked camera. The app should expose locomotion settings and keep teleportation or other movement modes as explicit alternatives.
- Desktop fallback is a separate controller; pointer lock is requested only by an explicit caller action.

## Tests

The Jest suite covers unsupported-browser fallback, feature allowlisting, session teardown, boundary evaluation/clamping, locomotion bounds, controller event normalization, and desktop listener cleanup:

```bash
npx jest src/xr/__tests__/xr-mode.test.js --runInBand
```
