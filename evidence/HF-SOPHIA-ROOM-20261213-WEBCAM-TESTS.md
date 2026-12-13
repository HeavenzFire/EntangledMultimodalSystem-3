# Webcam pipeline verification evidence

- Token: HF-SOPHIA-ROOM-20261213-V1
- Date: 2026-12-13
- Target: `src/webcam/`
- Test command: `node --test tests/webcam-pipeline.test.js tests/webcam-network-audit.test.js`
- Runtime: Windows 11 workstation ZDH, Node.js test runner
- Result: **12 passed, 0 failed, 0 skipped**

## Covered behaviors
1. Video-device enumeration filters non-camera inputs and supplies fallback labels.
2. Capture is refused unless explicit affirmative consent is supplied.
3. Device selection is passed as an exact device constraint.
4. Capture constraints disable audio.
5. Three.js VideoTexture is attached to a display mesh and the previous material map is restored.
6. Stop/disconnect stops all acquired tracks and verifies each `readyState === "ended"`.
7. Playback failure releases the acquired camera stream.
8. An externally ended track triggers cleanup.
9. Disposal is terminal and idempotent.
10. Camera switching stops the previous stream before requesting another.
11. Video-element construction failure releases already acquired tracks.
12. Disposing during a pending permission request cannot resurrect the pipeline.
13. Static egress audit rejects fetch, XHR, WebSocket, WebRTC peer connections, sendBeacon, MediaRecorder, and service-worker registration.
14. Audio-disabled constraint is asserted.

## Network audit disposition
The webcam runtime modules contain no media upload, signaling, transport, recording, telemetry, or persistence implementation. Allowed browser APIs are local device enumeration, user-mediated `getUserMedia`, local video playback, Three.js texture creation, and page lifecycle listeners.

**Limit:** This is source-level evidence plus unit tests, not a packet capture. It does not prove that unrelated browser extensions, host software, or other room modules emit no traffic. Before making an end-to-end zero-egress claim, validate the complete room in a clean browser profile with DevTools Network and OS-level outbound firewall/packet capture, then attach the captured destination list.

## Commit trail
- Initial feature branch: `feat/sophia-webcam-pipeline-20261213`
- Test suite run on the workstation against the branch contents after the startup/disposal hardening changes.
