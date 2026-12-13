# Webcam pipeline network audit

**Token:** HF-SOPHIA-ROOM-20261213-V1  
**Scope:** `src/webcam/**` runtime modules and the browser capture path.

## Allowed browser capabilities
- `navigator.mediaDevices.enumerateDevices()`: local device metadata enumeration.
- `navigator.mediaDevices.getUserMedia()`: browser-mediated local camera capture after an explicit user action.
- `HTMLVideoElement.play/pause/load`: local media presentation.
- `THREE.VideoTexture`: local GPU texture upload from the in-memory video element.
- Local `window.pagehide` / `beforeunload` listeners: shutdown only.

## Explicitly absent / prohibited
- `fetch`, `XMLHttpRequest`, `WebSocket`, `RTCPeerConnection`, `navigator.sendBeacon`.
- `MediaRecorder`, recording chunks, file writes, IndexedDB, localStorage, sessionStorage.
- Remote signaling, TURN/STUN, analytics, telemetry, external endpoints, upload destinations.
- Audio capture (`audio: false` in all capture constraints).

## Evidence and limits
- `tests/webcam-network-audit.test.js` statically fails if network transport, recording, or service-worker registration primitives are introduced into the webcam runtime modules.
- `tests/webcam-pipeline.test.js` verifies consent gating, video-only capture, device selection, texture attachment, failure cleanup, track-ended cleanup, disconnect, disposal, and verified track shutdown.
- The implementation has no code path that sends media or metadata to a remote endpoint.
- A static source audit is not a packet capture and cannot prove that the entire browser, extensions, host OS, or unrelated application code emits no traffic. For a stronger deployment claim, run the room in a fresh browser profile with DevTools Network recording and an OS-level outbound firewall/packet capture; record the destination list and confirm that webcam start/stop creates no requests. Camera permission UI itself is browser-managed.

## Reproduction
Run from the project root with Node.js 20+:
```sh
node --test tests/webcam-pipeline.test.js tests/webcam-network-audit.test.js
```
