# Presence Adapter v1

Continuity: `HF-SOPHIA-ROOM-20261213-V1`  
Component: `presence.adapter`  
Repository: `HeavenzFire/EntangledMultimodalSystem-3`

## Responsibility

The Presence Adapter coordinates the lifecycle of camera and microphone streams already acquired by the dedicated Webcam and Voice components. It is not a device-acquisition API and does not replace either component.

- Camera and microphone access is admitted only after the host authorization service returns ternary decision `+1` and echoes the exact consent and capability references.
- `-1 DENY`, `0 ABSTAIN`, missing authorization, stale/mismatched references, malformed streams and unsupported operations fail closed.
- Camera accepts video tracks only; microphone accepts audio tracks only.
- Duplicate attachment is rejected; the newly supplied stream is stopped to prevent a leaked capture.
- Consent revocation stops every stream attached to that exact consent reference.
- Shutdown stops every owned track and emits lifecycle metadata.
- The adapter does not call `getUserMedia`, create sockets, write files, persist media, record, upload, or forward audio/video bytes.

## Host contract

The composition root supplies:

- `authorize({ capability, resource, consent_ref, capability_ref })`, returning a policy decision and the exact references it authorized.
- `emit(type, payload, metadata)`, which constructs and validates the complete `heavenzfire.event.v1` envelope, assigns stream sequence/logical clock, and submits the accepted event to the canonical ledger.

The adapter never fabricates event IDs, sequence numbers, logical clocks, producer identity or event hashes. Those belong to the authenticated host/ledger boundary.

## Events

Emits `presence.media.state` with bounded metadata only:

- media kind and lifecycle state;
- track counts and live-track counts;
- consent and capability references;
- optional stop reason.

No device labels/IDs, raw tracks, media buffers, transcript, or user content enter event payloads. Host must enforce the private classification and bind producer identity; a producer label alone is not authentication.

Consumes `consent.revoked` and stops streams whose consent reference matches exactly.

## Integration boundary

- WebcamPipeline owns camera device selection, permission prompt and display attachment.
- VoiceController owns microphone capture, VAD, speech adapters and audio output.
- PresenceAdapter owns cross-media admission bookkeeping and shutdown/revocation fan-out.
- Composition root owns authorization, event validation, ordering, durable ledger writes and aggregate projections.
- The adapter does not claim durable presence across process restarts; active streams are ephemeral and must be reacquired after fresh consent.

## Verification status

Tests are authored in `tests/presence-adapter.test.mjs`. They cover exact allow, deny, abstain, revocation, mixed track types, duplicate attachment, metadata-only events and missing host dependencies. These tests have not yet been executed in a Node runtime in this work session. Browser permission UX, real MediaStream behavior, network/egress audit, event-schema integration and end-to-end stop/track-ended evidence remain open gates.
