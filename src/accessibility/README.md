# Agent 18 — Accessibility subsystem

A framework-agnostic accessibility layer for the Sophia 3D room and other HeavenzFire clients. CommonJS, zero runtime dependencies, no telemetry, no persistence, and no media capture.

## Surface

- **Input** — keyboard semantic actions; caller-fed Gamepad API snapshots; switch scanning bridge; consent-gated eye-gaze SDK bridge with confidence and dwell filtering. Device discovery, polling, SDK loading, and permissions remain in the host application.
- **Captions** — timed caption cues with deterministic seek and active-cue notifications. Render the active cue in a persistent, polite live region; do not put every frame into an assertive region.
- **Audio description** — timed semantic description events delivered once. A host speech engine may consume them. This module does not synthesize or record audio.
- **Comfort and presentation** — OS preference bootstrap, reduced-motion/ambient-pause policy, high-contrast state, bounded text scale, captions and audio-description preferences. No preference is written to disk.
- **Conformance** — WCAG 2.2 acceptance map and fail-closed evaluator. NOT_RUN is not a pass.

## Minimal integration

```js
const {
  InputRouter, CaptionTrack, AudioDescriptionTrack,
  AccessibilityPreferences, motionPolicy
} = require('./src/accessibility');

const input = new InputRouter({
  onAction: ({ action, source }) => roomControls.dispatch(action, { source })
});
const detachKeyboard = input.attachKeyboard(window);
// In the host's existing animation/update loop:
// input.feedGamepad(navigator.getGamepads()[0]);

const preferences = AccessibilityPreferences.fromMediaPreferences();
preferences.subscribe(p => {
  preferences.applyTo(document.documentElement);
  roomAnimation.setMotionPolicy(motionPolicy(p));
});

const captions = new CaptionTrack({
  onChange: cue => captionLiveRegion.textContent = cue?.text ?? ''
});
captions.add({ id: 'door-open', start: 12.2, end: 14.8, text: 'A door opens to the left.' });

const descriptions = new AudioDescriptionTrack({
  onDescription: item => speechQueue.enqueue(item.text, { priority: item.priority })
});
descriptions.add({ id: 'room-entry', at: 0, text: 'You are in a circular room. The exit is ahead.' });

// On room teardown:
detachKeyboard();
input.dispose();
captions.dispose();
descriptions.dispose();
```

## Host integration requirements

1. Map every meaningful 3D action to a semantic action; never require gaze, gesture, or spatial audio as the sole path.
2. Give every interactive mesh a synchronized DOM control or accessible scene representation with name, role, state, keyboard focus, and a visible focus indicator. A Three.js canvas alone is not a complete accessibility tree.
3. Provide a persistent caption region and user-controlled speech queue. Avoid speaking every visual update; descriptions must be concise, interruptible, and non-duplicative.
4. Respect reduced motion for camera movement, animated backgrounds, particles, transitions, and parallax. Keep essential state changes perceivable without animation.
5. Keep controls for captions, descriptions, contrast, text scale, and motion reachable by keyboard and switch. Preferences are in-memory only until the host explicitly supplies a privacy-reviewed persistence policy.
6. Do not activate camera, microphone, eye tracking, or third-party assistive SDKs here. The host must request explicit, purpose-specific permission and provide an obvious stop path.
7. Do not claim WCAG conformance from this module alone. Run the full matrix against the integrated room, including manual keyboard, screen-reader, zoom/reflow, caption accuracy, and cognitive walkthroughs.

## Acceptance

Run the repository's Jest suite with `npm test -- --runInBand`. The focused tests cover adapter lifecycle, deadzone behavior, gaze consent/dwell, timed captions/descriptions, preference constraints, and fail-closed reporting. The WCAG matrix lists 16 criteria/checks; the integration team must attach real evidence to every row. WCAG 2.2 AA is the target; criterion 2.3.3 is AAA and is included as a stronger motion-comfort goal.

## WCAG 2.2 mapping

See `wcag.js` for criterion IDs, conformance levels, methods, and acceptance statements. Automated checks cannot replace manual evaluation of focus order, keyboard traps, meaningful descriptions, caption quality, or assistive-technology behavior.
