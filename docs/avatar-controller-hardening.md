# Avatar Controller Hardening — Legion Instance 10

Token: `HF-SOPHIA-ROOM-20261213-V1`

## Scope

Builds on Agent 2's existing articulated avatar controller. This contribution hardens the controller boundary without replacing the rig, adding network services, or merging any branch.

## Changes

- Validate rig root transform, movement tuning, capsule dimensions, optional bounds and collision adapter shape at construction.
- Add public `setTurnInput()` with finite-value clamping.
- Make `setPosition()` apply sanitized coordinates and clear stale velocity.
- Ignore movement key events originating in editable controls.
- Fail closed when a collision adapter throws or returns malformed coordinates; never silently convert a broken collision adapter into pass-through movement.
- Validate room and obstacle bounds, and validate capsule resolution arguments.
- Clear transient input, pointer state and velocity on disposal.

## Event contract integration

The avatar controller remains a local presentation/input subsystem. It does not publish directly to `heavenzfire.event.v1`. The host composition root must construct the canonical envelope, authenticate the producer, allocate stream sequence/logical clock, validate event type and payload, and append durably through the authorized event bus. Do not put raw media, credentials or personal data in event payloads.

## Verification

Existing suite:
`node --test tests/avatar-controller.test.mjs`

Hardening suite:
`node --test tests/avatar-controller-hardening.test.mjs`

The GitHub connector can create and inspect commits/branches, but it does not provide a Node runtime in this session. Test files are authored; runtime execution and CI results remain pending and are not represented as passes.

## Explicit limits

- No browser rendering, real pointer-lock UX, physical device or room-physics validation is claimed.
- Procedural hierarchy is not a production skinned GLTF/VRM or motion-capture asset.
- IK targets exist; no IK solver is claimed.
- The controller does not authenticate callers; the host must gate access to control methods and input adapters.
- Collision adapters must be deterministic and trusted; a thrown or malformed result stops movement, but the host still owns authoritative world physics.
- No webcam, microphone, recording, upload, network, telemetry or external asset fetching is introduced.

## Human authority

Branch-only contribution. No merge, release or deployment. Zach retains approval and merge authority.
