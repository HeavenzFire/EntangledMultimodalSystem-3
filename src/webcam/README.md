# Sophia Room — local webcam display

This module supplies a local camera stream to a Three.js display mesh. It does not record, upload, relay, persist, or capture audio.

## Integration

```js
import * as THREE from "three";
import { WebcamPipeline } from "./webcam/webcam-pipeline.js";

const webcam = new WebcamPipeline({ THREE, onStateChange: console.info });
const cameras = await webcam.listDevices(); // enumerate only; no capture prompt

// Call only from a deliberate click/tap handler after explaining camera use:
await webcam.start({ consentGranted: true, deviceId: cameras[0]?.deviceId });
webcam.attachToMesh(roomScreenMesh);

// On a Stop control, room exit, or disconnect:
const shutdown = await webcam.disconnect();
if (!shutdown.verified) throw new Error("Camera tracks did not all report ended.");
```

The browser requires a secure context (HTTPS or localhost) and a user permission decision. Device labels may remain blank until permission has been granted. Camera switching shuts down the old stream before requesting the selected device.

## Lifecycle contract
- `idle -> requesting -> live`: only after explicit affirmative consent.
- `live -> stopping -> idle`: user stop, disconnect, page lifecycle, ended track, or failure.
- `dispose`: terminal state; future capture attempts reject.
- Capture uses `audio: false`; video element is muted and plays inline.
- Texture is disposed and original material map restored on shutdown.
- Every track is stopped and its `readyState` is returned in the shutdown report.

See [NETWORK-AUDIT.md](./NETWORK-AUDIT.md) for the egress scope and limitations.
