# Charon W12 — Acceptance Test Contract

**Owner:** Zachary Dakota Hulse  
**Date:** 2026-12-18  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Target branch:** `seegool/w12-charon-handoff-archive-zachary-dakota-hulse`  
**Scope:** Avatar presence lifecycle, identity-safe handoff, archive, and restoration.

## Status and boundary

This file defines an acceptance contract and executable test matrix. It does **not** claim that a Charon W12 lifecycle controller exists or that these cases have passed. At the inspected branch head, no Charon/W12/lifecycle/handoff/archive implementation or test file was present. The existing avatar code is a separate subsystem and is not treated as proof of this contract.

The implementation must expose a deterministic adapter to the test harness. Tests must use an isolated temporary local store and synthetic event fixtures; no network service, external worker, cloud account, real user media, or secrets are required.

## Required state model

- Lifecycle transitions: `YOUNG -> OLD -> YOUNG` (and explicit stop/restore states).
- Identity is a stable, immutable subject identifier, distinct from presentation age/state.
- Restoration is an explicit operation and must not be an implicit side effect of archive or handoff.
- Consent is explicit, scoped, revocable, and checked at each operation boundary.
- Kill switches must stop new work and prevent queued work from restarting.
- Local-first means media/state processing and archive storage remain on the configured local store unless a separately authorized export is explicitly invoked.
- Raw voice, audio, video, biometric, or other source media must not be retained by lifecycle metadata, handoff records, or archive manifests. Retention of derived metadata must be explicit, minimized, and inspectable.
- Classical-music reaction tests use synthetic event/feature fixtures; they test deterministic reaction routing, not playback, music recognition quality, or claims about emotional state.

## Acceptance matrix

| ID | Scenario | Stimulus / procedure | Pass condition / measured evidence |
|---|---|---|---|
| W12-A01 | Valid forward lifecycle | Create a consented test subject; transition YOUNG to OLD. | Exactly one accepted transition; resulting state is OLD; subject ID and identity fingerprint are unchanged. |
| W12-A02 | Valid return lifecycle | From OLD, request OLD to YOUNG. | Exactly one accepted transition; state is YOUNG; subject ID and identity fingerprint still match the initial values. |
| W12-A03 | Round-trip stability | Run YOUNG→OLD→YOUNG 100 times with deterministic fixtures. | 100/100 cycles complete; zero identity changes, duplicate subjects, or illegal states. Record per-transition latency and total duration; do not infer an SLA until one is approved. |
| W12-A04 | Identity/presentation separation | Change presentation age/state while holding identity constant. | Identity fields remain byte-for-byte stable; only allowlisted presentation fields change. |
| W12-A05 | Cross-subject isolation | Create two subjects and mutate/archive/restore one. | The other subject's identity, lifecycle state, consent, and archive references remain unchanged. |
| W12-A06 | Classical-music event routing | Feed a fixed synthetic classical-music event fixture and a fixed reaction mapping. | Same input and configuration produce the same reaction event; reaction is attributed to the correct subject; no raw audio is persisted. |
| W12-A07 | No unsupported inference | Feed empty, malformed, ambiguous, or out-of-policy music-event metadata. | System abstains or rejects deterministically; it does not invent a reaction or claim a measured emotional/medical state. |
| W12-A08 | Consent required | Attempt transition, handoff, archive, and restore without the matching consent scope. | Each operation is denied; zero state mutation; denial reason is auditable without source media. |
| W12-A09 | Consent revocation | Revoke consent with work queued, then attempt to drain the queue. | Queued and future operations are blocked; no post-revocation mutation or export occurs. |
| W12-A10 | Handoff continuity | Handoff a consented subject between two local test adapters. | Subject ID, lifecycle state, version, and integrity digest match; destination acknowledges receipt before source marks handoff complete. |
| W12-A11 | Handoff interruption | Interrupt before destination acknowledgement and retry. | Source remains recoverable; no split-brain active owner; retry is idempotent; exactly one authoritative owner is reported. |
| W12-A12 | Archive minimization | Archive a subject containing synthetic source-media markers and allowed metadata. | Archive contains only allowlisted metadata; raw-media markers, payloads, and source bytes are absent. Verify by manifest inspection and byte-level sentinel scan. |
| W12-A13 | Archive integrity | Alter one archived metadata byte and attempt restore. | Integrity verification fails closed; corrupted state is not restored; error is explicit and does not silently repair or overwrite evidence. |
| W12-A14 | Separate restoration | Archive, then invoke restore as a distinct consented operation. | Archive creation alone does not restore; explicit restore verifies consent, integrity, identity, and schema version before changing active state. |
| W12-A15 | Kill switch — session | Activate session kill switch during queued lifecycle work. | New work stops; queued work cannot execute; active operation reaches a documented safe boundary; no later mutation occurs. |
| W12-A16 | Kill switch — global | Activate global kill switch with multiple test subjects and adapters. | All adapters reject new work; queued work remains blocked; no automatic restart after process restart until explicit authorized re-enable. |
| W12-A17 | Local-only boundary | Run the full matrix with network access disabled and inspect outbound-call instrumentation. | All required local operations pass; outbound request count is exactly zero; no remote dependency is silently substituted. |
| W12-A18 | Data minimization / cleanup | Complete and revoke a test session; inspect temporary store, logs, cache, and archive manifest. | Source-media sentinels are absent from all retained locations; only declared metadata remains; cleanup result and retained-item count are reported. |
| W12-A19 | Invalid transition | Attempt every transition not in the declared state graph, including duplicate and stale-version requests. | Request is rejected or safely abstained; state and identity remain unchanged; no partial archive/handoff side effect occurs. |
| W12-A20 | Deterministic replay | Replay the same ordered event log against a clean test store 100 times. | Same final lifecycle state, identity digest, archive manifest digest, and decision sequence on all 100 runs. |

## Measurement protocol

For every test run, report:

1. Test ID, implementation revision, fixture seed, and environment.
2. Pass/fail/blocked count; do not count skipped or unexecuted cases as passing.
3. Initial and final subject identity digest, lifecycle state, and archive manifest digest where applicable.
4. Operation count, denied-operation count, unexpected mutation count, raw-media sentinel hits, and outbound request count.
5. Per-operation latency (median, p95, maximum) as observations only until an approved latency SLO exists.
6. For repeated tests, exact repetition count and mismatch count.

Hard safety gates: identity mismatches = 0; unauthorized mutations = 0; raw-media sentinel hits in retained data = 0; unexpected outbound requests = 0; post-kill-switch mutations = 0; corrupted archives restored = 0.

## Test execution and release gate

- Implement the adapter and controller before claiming executable acceptance.
- Run the focused Charon suite first, then the repository's supported full test command.
- Record exact commands, environment/dependency versions, exit codes, and test totals.
- A test is **PASS** only when it executed and met every stated condition; **FAIL** when an executed assertion is violated; **BLOCKED** when the required implementation/adapter/dependency is absent; **NOT RUN** when no execution occurred.
- Acceptance is not granted while any hard safety gate is non-zero or any required case is blocked/not run.
- CI results must be tied to the exact branch head SHA under test. Unrelated historical failures must be reported separately, not attributed to this change.

## Known implementation gap at contract creation

The inspected W12 branch had no Charon-specific implementation or test paths. Existing avatar-related modules do not expose the lifecycle, consent, handoff, archive, restoration, or kill-switch contract above. Therefore this matrix is a test contract only; it is not evidence of implementation or a passing acceptance run.
