# UF-07 — Avatar Rig

Repository: `HeavenzFire/EntangledMultimodalSystem-3`  
Branch: `uf-07-avatar-rig`

## Contract

- Accepts normalized pose landmarks supplied by either a local/offline or remote/online provider. Provider selection and transport remain outside this deterministic core.
- Rejects malformed, non-finite, out-of-bounds, low-freshness, over-sized, and unsupported-source input.
- Applies confidence filtering, bounded coordinate mapping, optional semantic controls, temporal smoothing, and a per-frame delta limit.
- Emits a `heavenzfire.event.v1` envelope containing rig controls only. Raw landmarks, camera frames, audio, and biometric media are not placed on the shared ledger.
- Performs no camera access, network access, persistence, telemetry, or device discovery. The caller owns consent, capture lifecycle, transport authentication, event IDs, and ledger durability.

## API

`AvatarRig.update(PoseFrame(...), now_ms=...)` returns bounded control values. Call `reset()` when a tracking session ends or the subject changes. `to_event(..., event_id=...)` creates the shared event envelope.

## Hybrid topology

Local and remote perception adapters can both produce the same `PoseFrame` contract. Offline operation needs only the local adapter; online collaboration can forward the minimized event to the shared ledger. Network fallback must not silently upload camera frames. Require explicit user consent and authenticated transport in the adapter/ledger layer.

## Validation

Run: `python -m unittest tests.test_avatar_rig -v`

The tests cover mapping bounds, confidence filtering, stale/future timestamps, NaN/range rejection, smoothing and rate limiting, raw-media omission, and reset behavior. This source patch has not been executed in the GitHub environment; CI must provide the authoritative run result.
