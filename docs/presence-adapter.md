# Presence Adapter v1

**Component:** `presence.adapter`  
**Contract:** `heavenzfire.event.v1`  
**Continuity:** `HF-SOPHIA-ROOM-20261213-V1`  
**Repository:** `HeavenzFire/EntangledMultimodalSystem-3`  
**Branch:** `feat/legion-7-presence-adapter-20261214`

## Responsibility

Composes injected webcam, microphone/voice, spatial-audio, and avatar/viseme owners. It does not own devices, open camera/microphone during registration or start, create sockets, persist media, or send media to a remote service. Browser permission and the visible user gesture remain the responsibility of the browser-facing device owner and composition root.

Required injected trust boundaries:
- `authorize(...)`: consent/capability decision; only boolean `true` or `{decision:"ALLOW"}` permits capture/output.
- `verifySource(producer,event)`: composition-root identity binding. Producer labels alone are not authentication.
- `emit(event)`: canonical event append callback. Composition root owns durable ledger writes and KARMA projection.
- Device owners: `webcam.request/disconnect`, `voice.listen/speak/interrupt`, `spatialAudio.stop`, `avatar.setViseme`.

## Operations

| Operation | Gate | Result |
|---|---|---|
| `camera.request` | `media.camera.capture` + user gesture | Camera lifecycle metadata |
| `camera.disconnect` | Webcam owner confirms `allTracksEnded:true` | Disconnected state |
| `microphone.listen` | `media.microphone.capture` + user gesture | Single capture by default; optional push-to-talk |
| `voice.speak` | `media.audio.output` | Local-only speech ID; audio bytes excluded from events |
| `voice.interrupt` | Stop-only | Interrupt voice and spatial playback |
| `presence.stop` | Stop-only | Best-effort shutdown of all owners |

## Event and privacy policy

- Consumes only `media.camera.state`, `media.microphone.state`, `voice.activity`, and `voice.viseme`.
- Validates required v1 envelope fields, session binding, classification, and composition-root source identity.
- Emits allowlisted metadata only. Camera frames, microphone buffers, PCM, credentials, and transcript content are not copied into events.
- Emits canonical v1 events with event UUID, correlation ID, causation ID where applicable, private classification, monotonic sequence, logical clock, and aggregate revision.
- Serializes event-sink writes so concurrent source events reach the sink in assigned sequence order.
- Composition root must append accepted events to the canonical transition ledger and create a separate KARMA evidence record referencing the same event ID and digest. This adapter does not misrepresent an injected callback as durable storage.

## Lifecycle and local verification

Registration and `start()` are hardware/network side-effect free. Health is `unknown` before start, `healthy` while ready, and `degraded` when shutdown owners fail. Stop attempts voice interruption, spatial stop, and webcam disconnect even if one owner throws.

Run:
```sh
node --check src/unified-field/adapters/presence-adapter.mjs
node --test tests/presence-adapter.test.mjs
```

The focused tests use fake injected owners. They do not validate physical devices, browser permission UX, spatial output hardware, actual model inference, cross-process authentication, OS-level egress, durable ledger writes, KARMA signing, or encrypted storage. Those remain host/composition-root acceptance responsibilities.

## Cross-verification of sibling voice work

Reviewed `HeavenzFire/HeavenzFire` `main`:
- `UnifiedField/Voice/voice-pipeline.cjs` exposes `onSpeechStart`, `onSpeechEnd`, and `onViseme` callbacks and uses transient local audio handling.
- `UnifiedField/Voice/voice-service.cjs` reports `avatarBody: "viseme_callback_seam_only"` and `digitalBrain: "endpoint_available_not_wired"`.
- `UnifiedField/Voice/README.md` leaves browser microphone UX, acoustic barge-in, Avatar Body routing, and end-to-end lip sync outstanding.

Independent finding: the voice sibling is a viable local owner to adapt, not an end-to-end presence integration. The public architecture branch did not contain the documented webcam path `src/webcam/webcam-pipeline.js`; a matching webcam runtime implementation was not found in the sibling repository search. This component supplies the composition seam and does not claim the webcam-to-avatar path is wired.
