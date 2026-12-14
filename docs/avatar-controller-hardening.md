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
- Validate room and obstacle bounds, snapshot caller-owned obstacle coordinates, reject impossible capsule/room fits, and validate capsule resolution arguments.
- Keep four IK target transforms root-local; avatar root translation must not be applied twice.
- Expose an immutable, fault-isolated `onStateChange` observer so host composition can bridge state transitions into the shared event bus without coupling the controller to persistence.
- Clear transient input, pointer state and velocity on disposal.

## Event contract integration

The canonical envelope schema and in-process bus are under review in Instance 9 PR #302 (`contracts/event-envelope-v1.schema.json`, `src/events/contracts.mjs`, `src/events/event-bus.mjs`). The avatar controller remains a local presentation/input subsystem and does not publish raw events itself. Its immutable `onStateChange` snapshot is the adapter boundary. The host composition root must register an `avatar.state_changed` payload contract, construct the complete canonical envelope, authenticate the producer, allocate stream sequence/logical clock, and append durably through the authorized bus. Do not put raw media, credentials or personal data in event payloads. No wire-level publication is claimed until the host adapter is exercised end to end.

## Verification

Existing suite:
`node --test tests/avatar-controller.test.mjs`

Hardening suite:
`node --test tests/avatar-controller.test.mjs tests/avatar-controller-hardening.test.mjs tests/avatar-rig-transform.test.mjs`

The GitHub connector can create and inspect commits/branches, but it does not provide a Node runtime in this session. Test files are authored. CI is configured to run the new transform/observer regression suite; execution status must be read from the workflow before a passing verdict is recorded.

## Explicit limits

- No browser rendering, real pointer-lock UX, physical device or room-physics validation is claimed.
- Procedural hierarchy is not a production skinned GLTF/VRM or motion-capture asset.
- IK targets exist; no IK solver is claimed.
- The controller does not authenticate callers; the host must gate access to control methods and input adapters.
- Collision adapters must be deterministic and trusted; a thrown or malformed result stops movement, but the host still owns authoritative world physics.
- No webcam, microphone, recording, upload, network, telemetry or external asset fetching is introduced.

## Human authority

Branch-only contribution. No merge, release or deployment. Zach retains approval and merge authority.
