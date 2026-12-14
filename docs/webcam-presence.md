# Webcam Presence Controller — Legion Instance 11

Task: `HF-SOPHIA-ROOM-20261213-V1`  
Component: `webcam.presence`  
Repository: `HeavenzFire/EntangledMultimodalSystem-3`

## Scope

This controller is the browser-facing camera acquisition layer. It composes with `PresenceAdapter` from Legion Instance 7; it does not duplicate authorization or event-envelope responsibilities.

## Privacy and safety invariants

- Camera acquisition occurs only when the host calls `start()` from an explicit user gesture. Construction and health checks never prompt for camera access.
- The browser permission prompt is necessary but not sufficient: `PresenceAdapter.attach()` must also return exact policy `+1 ALLOW` bound to the supplied consent and capability references.
- Requests audio-off and rejects empty, audio-only, or mixed-track streams.
- Late grants after cancellation, stop, or disposal are stopped and never retained. In-flight permission/authorization work remains serialized so a canceled late grant cannot race a new start.
- Preview is optional, local-only, muted, and inline. No frame reads, snapshots, recording, persistence, sockets, telemetry, upload, or media-byte event payloads.
- Track-ended events, explicit stop, and disposal detach the camera and stop all tracks.
- The canonical `heavenzfire.event.v1` envelope and durable ledger append remain owned by the host through PresenceAdapter's event writer.

## Integration

```js
import { PresenceAdapter } from "./presence-adapter.mjs";
import { WebcamPresence } from "./webcam-presence.mjs";

const presence = new PresenceAdapter();
await presence.start({ authorize, emit, sessionId });

const webcam = new WebcamPresence({
  mediaDevices: navigator.mediaDevices,
  presenceAdapter: presence,
  previewElement: document.querySelector("video#local-preview"),
});

// Invoke only from an explicit user click handler.
startButton.addEventListener("click", async () => {
  const result = await webcam.start({
    consentRef: currentConsentRef,
    capabilityRef: currentCameraCapabilityRef,
  });
  renderCameraState(result);
});

stopButton.addEventListener("click", () => webcam.stop("user_stopped"));
window.addEventListener("pagehide", () => { void webcam.dispose(); });
```

The caller must obtain consent and capability references from the authenticated host. Do not hardcode or mint them in the browser. Serve from a secure context (HTTPS or localhost); browser permission UX and OS camera indicators remain browser/platform responsibilities.

## API

- `new WebcamPresence({ mediaDevices, presenceAdapter, previewElement? })`
- `start({ consentRef, capabilityRef, video? })`
- `cancelPending()` invalidates an unresolved permission request; late grants are stopped.
- `stop(reason?)` detaches and stops an active stream.
- `dispose()` is terminal and idempotent.
- `health()` reports state and explicit no-frame/no-record/no-network/no-persistence invariants.

## Verification

Command: `node --test tests/webcam-presence.test.mjs`  
Local execution: 10 passed, 0 failed (Node v22.16.0).

Automated tests use fake MediaStream tracks and a fake preview element. They do not prove browser permission UI, real device behavior, physical camera indicator behavior, browser-specific autoplay, OS egress, or durable ledger integration. Those remain integration gates before production use.
