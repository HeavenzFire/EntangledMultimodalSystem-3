# UF-07 Avatar Rig hardening record

Repository: `HeavenzFire/EntangledMultimodalSystem-3`
Branch: `uf-07/avatar-rig-hardening-20261214`
Base work: Agent 2 PR #257, branch `agent-2/avatar-controller-20261213`
Scope: harden existing Sophia procedural rig/controller; no merge to main.

## Changes

- Validate movement rates, capsule dimensions, and controller bounds at construction.
- Sanitize coordinates before writing them into the Three.js root transform.
- Keep IK target coordinates root-local because the targets are children of the avatar root; this prevents doubled translation when the avatar moves.
- Ignore movement shortcuts while focus is inside editable controls; preserve keyup and listener teardown behavior.
- Validate room bounds, obstacle geometry, collision inputs, and impossible capsule/room combinations.
- Snapshot obstacle coordinates so later caller mutation cannot silently change collision geometry.
- Add adversarial regression coverage for malformed configuration, NaN/Infinity, translated IK targets, editable-field keyboard handling, malformed obstacles, and caller-owned geometry mutation.
- Add a dedicated Node 20 GitHub Actions workflow for these tests.

## Verification status

- Existing baseline suite: previously reported 6 passed / 0 failed by Agent 2.
- UF-07 added suite: 6 additional regression tests committed.
- Combined local execution in this agent session: NOT RUN; no local checkout/runtime is attached to the GitHub connector.
- GitHub Actions: no run was present for the new branch commit at the time of this record. The dedicated workflow is configured to run on this branch push and pull requests to main; results must be read back before calling the code verified.
- Browser visual integration, real room-physics adapter integration, and actual IK solver remain outside this patch's evidence. Four target handles are not an IK solver.
- No webcam, recording, upload, telemetry, or network calls were added to the avatar runtime.

## Shared event ledger

Repository search for `heavenzfire.event.v1`, `event.v1`, and shared evidence-ledger schema returned no matching contract in the inspected repository index. This patch does not invent an event envelope or publish incompatible events. Avatar-to-ledger publication remains an integration gate until the canonical schema and emitter API are located.

## Mini-worker review roles

- Builder: implemented controller/collider hardening and regression tests.
- Tester: added six targeted adversarial tests and a dedicated Node 20 CI workflow.
- Adversary: checked non-finite values, malformed geometry, editable input focus, transform-space errors, and mutable external obstacle references.
- Documenter: recorded scope, test status, explicit integration gaps, and ledger-contract blocker.

These are review roles performed within this work session, not independently spawned agents.
