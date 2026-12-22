# UF-08 Pose Protocol

**Repository:** `HeavenzFire/EntangledMultimodalSystem-3`  
**Branch:** `feat/uf-08-pose-protocol-20261214`  
**Protocol:** `1.0.0`  
**Event contract:** `heavenzfire.event.v1`  
**Event type:** `avatar.pose_observed`

## Scope and trust boundary

UF-08 is a dependency-free boundary between a pose detector and avatar/room consumers. It validates and normalizes MediaPipe-style normalized image landmarks (indices 0–32). It does not acquire camera frames, store video, identify a person, infer emotion or intent, or perform network I/O.

## Validation rules

- Explicit affirmative consent and a bounded consent reference are mandatory.
- Timestamp must be finite and positive, no older than 5 seconds, and no more than 250 ms in the future by default. Host clock and limits are injectable for deterministic tests.
- Coordinate space must be `mediapipe_normalized_image`.
- 17–33 unique landmarks are accepted; each index is 0–32.
- x/y are finite normalized values in [0, 1]; z is finite and bounded to [-5, 5].
- Optional visibility/presence confidence values are finite and in [0, 1].
- Unknown landmark properties, malformed values and duplicate indices fail closed.
- Low confidence is marked `degraded`; no semantic interpretation is added.
- Returned observations and landmark records are immutable and contain only the allow-listed fields.

## Event integration

`registerPoseEventContract(registry)` installs the event-specific payload validator. `createPoseEvent` revalidates the observation at the event boundary and projects only allow-listed pose fields into the canonical `heavenzfire.event.v1` envelope. Host-owned UUIDs, producer identity, aggregate revision, stream sequence and logical clock are mandatory. Event classification is `private`; the consent reference is attached to `consent_refs`. No raw frame, image, audio, biometric value or device identifier is emitted.

`publishPoseObservation` requires an injected event bus with `publish` and an authenticated host principal. The host composition root must authenticate/authorize the principal, allocate monotonic stream sequence and logical clock, register `avatar.pose_observed` with the event contract registry, and use the durable event-store adapter. UF-08 does not claim to implement distributed consensus, durable storage, cryptographic signatures, or event replay.

## Local-first and hybrid operation

Pose normalization is pure and has no browser, camera, filesystem, cloud or network dependency. A local detector can call it offline. A remote worker may send an already-authorized observation to the host boundary, but remote transport, encryption, capability checks, replay protection and consent revocation remain host responsibilities. No remote dependency is required for local operation.

## Verification

Run:

```sh
node --test tests/pose-protocol.test.mjs
```

Tests cover valid normalization, immutability/data minimization, consent denial, stale/future timestamps, unsupported coordinate spaces, count/index/range validation, low confidence, canonical event projection, invalid host envelope, and authorized bus publication.

The GitHub connector in this session can create and inspect repository objects but does not execute Node.js. Therefore authored tests are not represented as executed or passing. CI must run the command above before merge.

## Safety and non-goals

- Pose landmarks are sensitive biometric-adjacent data; classify them private and enforce least-privilege access and short retention at the host.
- Never publish raw camera frames or use landmarks for face recognition, identity matching, emotion diagnosis, intent attribution, employment/school discipline, or coercive monitoring.
- Consent must be revocable at the host; a reference alone is not proof of current authorization.
- Consumers must treat missing, stale, low-confidence or rejected pose as unavailable, never fabricate a replacement.
- No main-branch changes, merge, deployment, telemetry or third-party service are introduced by this contribution.

## Mini-worker review record

- **Builder:** implementation and deterministic tests authored.
- **Tester:** adversarial cases encoded in `tests/pose-protocol.test.mjs`; runtime execution pending CI.
- **Adversary:** reviewed consent bypass, stale/future frames, NaN/Infinity, duplicate/out-of-range landmarks, extra fields, envelope spoofing, raw-frame leakage and unauthenticated publish paths. The API requires host-supplied canonical metadata and principal; production host must still enforce principal authorization and consent revocation.
- **Documenter:** this contract, integration boundary and verification limits recorded here.
