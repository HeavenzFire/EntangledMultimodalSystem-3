# UF-07 Avatar Rig — cross-verified hardening record

Repository: `HeavenzFire/EntangledMultimodalSystem-3`
Branch: `uf-07/avatar-rig-crossverify-20261214`
Base: `feat/legion-10-avatar-hardening-20261214` (Legion 10 PR #307)
Upstream avatar foundation: Agent 2 PR #257
Event contract dependency: Instance 9 PR #302

## Changes delivered

- Corrected IK target coordinate space: targets are children of `rig.root`, so all hand/foot targets now remain root-local when the avatar is translated.
- `setPosition` now refreshes IK targets immediately, returns a sanitized position snapshot, and preserves Legion 10's stale-velocity reset.
- Enforced capsule height >= 2 * radius and rejected capsules that cannot fit inside room bounds.
- Added immutable `onStateChange` snapshots for host composition. Observer exceptions and rejected promises are captured in `lastObserverError` and do not interrupt locomotion.
- Added regression tests for translated IK targets, finite coordinate sanitization, velocity reset, impossible capsule geometry, obstacle snapshot isolation, immutable state snapshots, observer fault isolation, and shared event-payload validation.
- Added `src/avatar/event-contract.mjs`, which registers a strict `avatar.state_changed` payload validator with the canonical `EventContractRegistry` from Instance 9 PR #302.
- Extended Legion 10's existing Node 22 CI workflow to run the new regression suite.

## Shared event ledger integration boundary

Cross-verified Instance 9 PR #302. Its schema requires `schema: heavenzfire.event.v1`, UUID event/session/correlation identifiers, stream ID and positive sequence, node-scoped logical clock, producer identity, event type, aggregate, classification, and payload. Its bus requires an authenticated host principal and a registered event-type validator; it serializes publication and appends before delivery.

Avatar does not fabricate event IDs, producer identity, stream sequence, logical clocks, or authorization. It exposes immutable state-transition snapshots through `onStateChange`. The host composition root calls `registerAvatarEventContract(eventBus.registry)`, builds the canonical envelope, authenticates the producer, and publishes through the authorized event bus. End-to-end publication remains pending host-composition integration; this component does not claim to have written to the shared ledger.

## Mini-worker review roles

- Builder: implemented root-local IK, stricter capsule geometry, and observer adapter.
- Tester: added focused regression tests and extended the existing Node 22 workflow.
- Adversary: checked translated root coordinates, NaN/Infinity, impossible capsule fit, external obstacle mutation, immutable event snapshots, and callback faults.
- Documenter: updated avatar integration guidance and this evidence record.
- Cross-verifier: inspected Legion 10 PR #307 and Instance 9 PR #302; preserved their boundaries rather than creating duplicate controller or event-bus systems.

These are review roles performed within this session, not independently spawned agents.

## Verification status

- Existing Agent 2 suite: six tests were reported passing in PR #257; not rerun in this session.
- Legion 10 hardening suite: tests authored in PR #307; CI status must be read back.
- UF-07 transform/observer/event-contract suite: authored; CI status pending at record creation.
- Browser rendering, pointer-lock UX, real room physics, production skinned model, and host-to-ledger publication: not verified.
- Four IK target handles are not an IK solver. Procedural articulated geometry is not a production skinned GLTF/VRM asset.
- No webcam, microphone, recording, upload, telemetry, or network behavior was added.

## Authority

Draft branch only. No merge, release, or deployment. Main remains untouched; Zach retains merge authority.
