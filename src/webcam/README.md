# UF-05 Webcam Eyes — local camera presence

This module supplies a user-authorized local camera stream to a Three.js display mesh. It does not record, upload, relay, persist, or capture audio.

## Integration

```js
import * as THREE from "three";
import { WebcamPipeline } from "./webcam/webcam-pipeline.js";
import { createWebcamEventReporter } from "./webcam/webcam-event-ledger.js";

// Inject the application's local shared ledger. No network transport is created here.
const reportWebcamEvent = createWebcamEventReporter({ ledger: sharedLedger });
const webcam = new WebcamPipeline({ THREE, onStateChange: reportWebcamEvent });
const cameras = await webcam.listDevices(); // enumerate only; no capture prompt

// Call only from a deliberate click/tap handler after explaining camera use:
await webcam.start({ consentGranted: true, deviceId: cameras[0]?.deviceId });
webcam.attachToMesh(roomScreenMesh);

// On Stop, room exit, or disconnect:
const shutdown = await webcam.disconnect();
if (!shutdown.verified) throw new Error("Camera tracks did not all report ended.");
```

## Shared event ledger

The reporter appends lifecycle metadata using the `heavenzfire.event.v1` envelope. The event source is `uf-05.webcam-eyes`; event type is `webcam.state.changed`. Payload contains only component, state, an allowlisted lifecycle reason, and optional shutdown verification. It deliberately excludes camera IDs/labels, frames, stream objects, audio, and user identity.

The adapter expects an injected local ledger exposing `append(event)`. It does not discover or instantiate a global ledger, and does not open a socket or make an HTTP request. Wire the application's canonical ledger instance at the room composition root. If the canonical event envelope changes, adapt this boundary rather than widening webcam permissions.

## Lifecycle and privacy contract

- Capture starts only after explicit affirmative user consent.
- Device enumeration does not request capture permission.
- Capture uses `audio: false`; the video element is muted and plays inline.
- Switching devices stops the old stream before requesting the selected device.
- Stop, disconnect, page lifecycle, ended track, startup failure, and disposal trigger cleanup.
- Every track is stopped; shutdown reports whether every track reached `readyState === "ended"`.
- Texture is disposed and original material map restored on shutdown.
- Browser requires HTTPS or localhost and a user permission decision.

See [NETWORK-AUDIT.md](./NETWORK-AUDIT.md) for source-level egress scope and limits.
