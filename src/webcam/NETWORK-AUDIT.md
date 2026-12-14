# Webcam pipeline network audit

**Scope:** `src/webcam/**` runtime modules and the browser capture path.

## Allowed browser capabilities
- `navigator.mediaDevices.enumerateDevices()`: local device metadata enumeration.
- `navigator.mediaDevices.getUserMedia()`: browser-mediated local camera capture after an explicit user action.
- `HTMLVideoElement.play/pause/load`: local media presentation.
- `THREE.VideoTexture`: local GPU texture upload from the in-memory video element.
- Local `window.pagehide` / `beforeunload` listeners: shutdown only.
- Injected local ledger `append(event)`: lifecycle metadata only; the webcam package creates no transport.

## Explicitly absent / prohibited
- `fetch`, `XMLHttpRequest`, `WebSocket`, `RTCPeerConnection`, `navigator.sendBeacon`.
- `MediaRecorder`, recording chunks, file writes, IndexedDB, localStorage, sessionStorage.
- Remote signaling, TURN/STUN, analytics, telemetry, external endpoints, upload destinations.
- Audio capture (`audio: false` in all capture constraints).
- Camera frames, stream handles, device identifiers, and labels in ledger events.

## Evidence and limits
- `tests/webcam-network-audit.test.js` statically fails if network transport, recording, or service-worker registration primitives are introduced into webcam runtime modules.
- `tests/webcam-event-ledger.test.js` verifies the `heavenzfire.event.v1` event envelope, state lifecycle, allowlisted reason, shutdown verification, and exclusion of device identifiers.
- `tests/webcam-pipeline.test.js` covers consent gating, video-only capture, device selection, texture attachment, failure cleanup, track-ended cleanup, disconnect, disposal, and verified track shutdown.
- A source audit is not a packet capture and cannot prove that the entire browser, extensions, host OS, or unrelated application code emits no traffic. Before making an end-to-end zero-egress claim, validate the complete room in a clean browser profile with DevTools Network and OS-level outbound firewall/packet capture.

## Reproduction
Run from the project root with Node.js 20+:
```sh
node --test tests/webcam-pipeline.test.js tests/webcam-network-audit.test.js tests/webcam-event-ledger.test.js
```
