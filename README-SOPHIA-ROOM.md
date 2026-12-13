# Sophia's Room — Milestone 001

Continuity token: `HF-SOPHIA-ROOM-20261213-V1`

## Scope

A local-first Three.js room with a movable first-person avatar and a physical in-world display surface. Zach's webcam is requested only after the user presses **Enable webcam** and grants the browser's camera permission. The live stream is rendered as a local Three.js VideoTexture.

## Privacy boundary

- Camera capture uses `navigator.mediaDevices.getUserMedia({ video: true, audio: false })`.
- No camera request occurs on page load.
- No audio capture, MediaRecorder, network upload, telemetry, or remote signaling is implemented in this milestone.
- Stop Webcam stops every MediaStream track and clears the video element's `srcObject`.
- Browser camera APIs require localhost or HTTPS. The room itself can be served entirely from local files after dependencies are installed.

## Requirements

- Node.js 20+
- npm
- A modern WebGL-capable browser with camera permission support

## Reproduction

From repository root:

```bash
npm install
npx http-server . -p 8080 -c-1
```

Open `http://localhost:8080/sophia-room.html`. The Three.js import map resolves the already-installed local package at `node_modules/three`; no runtime CDN is used.

Click **Enable webcam** and grant permission to put the live local camera feed on the room's wall display. Click **Stop webcam** to stop all tracks. Use WASD to move and the mouse to look; click the room to capture the pointer and press Esc to release it.

## Tests

```bash
npx jest tests/room-security.test.js --runInBand
```

The tests inspect the implementation for explicit permission gating, track cleanup, absence of upload/recording APIs, and bounded keyboard movement. They are not a substitute for real-browser verification.

## Acceptance checklist

- [ ] Room renders in a local browser.
- [ ] WASD movement works and stays within room bounds.
- [ ] Camera remains off until the explicit button is pressed.
- [ ] Permission prompt appears and authorized live video appears on the in-world screen.
- [ ] Stop Webcam ends tracks and restores the placeholder.
- [ ] Browser network panel shows no app-initiated outbound requests after local assets load.
- [ ] Capture actual screenshots in `evidence/` with consent.

## Honest status

This is the foundation implementation, not a claim of completed browser acceptance. Automated tests and screenshots remain pending independent execution/capture.
