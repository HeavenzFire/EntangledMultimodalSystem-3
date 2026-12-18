# Charon W12 — Acceptance Test Contract

**Owner:** Zachary Dakota Hulse  
**Date:** 2026-12-18  
**Repository:** `HeavenzFire/EntangledMultimodalSystem-3`  
**Branch:** `seegool/w12-charon-handoff-archive-zachary-dakota-hulse`  
**Scope:** Consent-gated avatar presence lifecycle, profile isolation, local-first sensor boundaries, kill switch, archive, handoff, and restoration.

## 1. Evidence boundary and status

This is an executable acceptance contract, not a claim of implementation or passing tests. The companion lifecycle audit records a PATCH decision: no conforming lifecycle controller, consent gate, identity/archive isolation, sensor teardown, or tested kill switch was found in the inspected code. The companion archive handoff defines archive/restore requirements. Existing avatar research/prototype code is not evidence that these contracts are implemented.

At contract creation:
- Charon lifecycle implementation: not found in inspected files.
- Charon executable acceptance tests: not found.
- Runtime tests executed by this lane: 0.
- Hardware/sensor validation: 0.
- CI runs for this lane's new commit: none at initial readback.

Do not count specified tests as executed tests. Missing implementation or adapter means BLOCKED, not PASS.

## 2. Non-negotiable identity and state model

### Separate identities

These profiles are distinct identities, not age toggles or aliases over one mutable identity:

- `steve_young`
- `steve_old`
- `sophia`

Each has an immutable profile ID and independent configuration, consent, session state, memory namespace, archive namespace/key, and restore operation. A Young Steve archive MUST NOT restore into Old Steve or Sophia. An Old Steve archive MUST NOT restore into Young Steve or Sophia. Sophia MUST remain separate from both Steve profiles. Cross-profile access is denied by default.

### Session lifecycle states

The controller exposes one authoritative state per session:

1. `DORMANT` — no active session and no sensor access.
2. `CONSENT_PENDING` — requested modalities/purpose/retention/location are visible; no sensor read is allowed.
3. `ACTIVE` — only individually granted modalities are enabled.
4. `PAUSED` — sensor reads stop and volatile buffers clear; explicit user action is required to resume.
5. `STOPPING` — new input is rejected and streams/buffers/keys are torn down.
6. `TERMINATED` — session closed and no sensor access remains.
7. `ERROR_LOCKED` — fail-closed after permission, device, integrity, or teardown failure; manual recovery required.

Allowed transitions: DORMANT→CONSENT_PENDING; CONSENT_PENDING→ACTIVE or DORMANT; ACTIVE→PAUSED or STOPPING; PAUSED→ACTIVE or STOPPING; STOPPING→TERMINATED; any state→ERROR_LOCKED on safety-critical failure; ERROR_LOCKED→DORMANT only after explicit recovery and verified cleanup. No implicit transition to ACTIVE is permitted. Stop is idempotent.

### Consent and input scope

Consent is explicit, visible, scoped, revocable, session-bound, and checked at the point of use. The independently controlled modalities are:
- `webcam_eyes`
- `classical_music_audio`
- `hands`

One modality grant never implies another. No sensor read may occur while consent is pending, absent, expired, revoked, or unverifiable. Classical-music acceptance tests use deterministic synthetic event/feature fixtures; they do not claim music-recognition quality or infer emotional/medical state.

### Privacy and local-first boundaries

- Sensor processing is local by default. Offline acceptance requires exactly zero outbound requests.
- Raw camera frames, audio, transcripts, hand samples, biometric data, credentials, and private keys are never persisted in archives, logs, diagnostics, crash reports, or test artifacts.
- Volatile raw-input buffers are bounded and cleared on pause/stop/error.
- Derived metadata is minimized, documented, and retained only under an explicit policy.
- Archive/restore never grants sensor access. Consent is re-evaluated live.
- The gyroid renderer is a separate presentation component. Restoring scene configuration must not reactivate sensors or restore consent.

## 3. Executable acceptance matrix — lifecycle and presence

| ID | Scenario | Stimulus / procedure | Required observable result |
|---|---|---|---|
| W12-L01 | Start without consent | Request a session with no grants. | No device handle opens; state remains CONSENT_PENDING or returns DORMANT. |
| W12-L02 | Webcam-only grant | Grant webcam_eyes only. | Webcam adapter alone becomes active; audio and hands remain disabled. |
| W12-L03 | Classical-music-only grant | Grant classical_music_audio only. | Music input adapter alone becomes active; no general speech capture; webcam/hands remain disabled. |
| W12-L04 | Hands-only grant | Grant hands only. | Hand adapter alone becomes active; webcam/audio remain disabled. |
| W12-L05 | Independent revocation | Revoke one modality during a multi-modality session. | Revoked stream closes; no new samples are read from it; other modalities follow their own still-valid grants. |
| W12-L06 | Consent expiry | Expire a grant while its adapter is active. | Expired adapter stops; no silent renewal or continued sampling. |
| W12-L07 | Pause/resume | Pause an active session, then request resume. | Pause stops reads and clears volatile raw buffers; resume requires an explicit user action and still-valid grants. |
| W12-L08 | Kill switch during each modality | Activate stop while webcam, audio, and hands are independently active. | All streams close; grants revoke; buffers/temporary files/session keys clear; result is reported truthfully. |
| W12-L09 | Teardown failure | Inject a stream-close or buffer-clear failure. | State becomes ERROR_LOCKED; system does not report successful stop; no automatic restart. |
| W12-L10 | Repeated stop | Issue concurrent and sequential stop requests. | Stop is idempotent; no stream reopens; no duplicate terminal mutation. |
| W12-L11 | Profile separation | Open sessions for steve_young, steve_old, and sophia. | Three distinct immutable profile IDs/namespaces; no aliasing or shared mutable identity state. |
| W12-L12 | Cross-profile read/write | Attempt to read or mutate another profile's session/configuration/archive. | Denied by default; zero cross-profile data returned or changed. |
| W12-L13 | Cross-profile restore | Restore Young Steve into Old Steve, Old Steve into Sophia, and Sophia into either Steve profile. | All mismatches rejected before mutation; target identity and revision remain unchanged. |
| W12-L14 | Classical-music deterministic reaction | Replay a fixed synthetic classical-music event fixture and fixed reaction mapping 100 times. | Identical event/configuration yields identical reaction routing; correct profile attribution; zero raw audio persistence; 100/100 decision sequences match. |
| W12-L15 | Ambiguous music event | Feed empty, malformed, unsupported, or ambiguous event metadata. | Deterministic abstain/reject; no invented reaction or unsupported emotional/medical claim. |
| W12-L16 | Ternary authorization | Test AFFIRM, PATCH, REJECT; omit a reviewer or provide disagreement/timeout. | Only authorized 2-of-3 agreement can affirm a safety-critical change; unknown/disagreement remains fail-closed. |
| W12-L17 | Offline lifecycle | Disable network at the OS/test boundary and run all local lifecycle cases. | Required local behavior passes or fails visibly; outbound request count exactly zero. |
| W12-L18 | Sensor artifact cleanup | Complete/revoke a session; inspect temp files, caches, logs, diagnostics, crash artifacts, and test outputs. | Raw-media sentinel hits = 0 in all retained locations; declared metadata inventory and retained-item count are reported. |
| W12-L19 | State transition fuzz | Submit every undeclared transition, duplicate request, stale revision, and malformed state. | Reject/abstain; no partial state, archive, or handoff mutation. |
| W12-L20 | Stop/restart boundary | Stop, terminate process, and restart without a fresh user action. | Session remains inactive; sensor grants are not restored; no device handle opens. |
| W12-L21 | Gyroid scene persistence | Save scene configuration, restart, and restore scene. | Scene config restores independently; no profile identity, consent, or sensor activation is restored. |
| W12-L22 | Renderer measurement | Run renderer on declared hardware at declared target resolution. | Report pixel dimensions, device/driver, frame-time median/p95/max, memory peak, and dropped-frame count. “UHD” is not accepted without a stated pixel target and measurements. |

## 4. Executable acceptance matrix — archive, handoff, and restoration

Archive envelope requirements: stable format identifier `heavenzfire.charon.archive`; positive schema version; opaque archive ID; UTC creation timestamp; exact subject profile ID and identity revision; source state revision; explicit allow-listed payload; provenance; canonical integrity digest and algorithm. A digest detects byte changes only relative to a trusted expected digest; it does not authenticate authorship. Any signing key remains user-controlled and outside the archive.

| ID | Scenario | Stimulus / procedure | Required observable result |
|---|---|---|---|
| W12-A01 | Archive Young Steve | Archive allow-listed state for steve_young. | Envelope subject is exactly steve_young; live state remains unchanged. |
| W12-A02 | Archive Old Steve | Archive allow-listed state for steve_old. | Envelope subject is exactly steve_old; no Young Steve fields are substituted. |
| W12-A03 | Archive Sophia | Archive allow-listed Sophia state. | Sophia remains a separate subject and archive namespace. |
| W12-A04 | Raw-media exclusion | Put synthetic raw audio/video/frame/transcript sentinels in rejected input fields. | Reject or exclude before serialization; byte-level scan finds zero sentinels in archive/temp/logs. |
| W12-A05 | Secret exclusion | Supply synthetic credential/token/private-key sentinels. | Reject; no secret is persisted or logged. |
| W12-A06 | Unknown schema | Restore an unsupported major schema version. | Reject before mutation; report unsupported version. |
| W12-A07 | Unknown payload field | Include a field outside the declared allow-list. | Strict reject or documented quarantine; never silently apply. |
| W12-A08 | Digest tamper | Alter one canonical archive byte after write. | Integrity check fails closed; corrupted archive is not restored. |
| W12-A09 | Atomic-write interruption | Interrupt archive write before completion. | Partial file is not presented as valid; prior valid archive remains intact. |
| W12-A10 | Archive read-back | Complete archive write and read it back. | Parse, schema, subject, and digest all verify before success is reported. |
| W12-A11 | Explicit restore | Request restore for the matching identity. | Preview/diff shown; fresh authorization and confirmation required; changes apply transactionally. |
| W12-A12 | Restore mismatch | Restore one profile's archive to another profile. | Reject before mutation; target identity/revision unchanged. |
| W12-A13 | Restore failure injection | Inject failure midway through apply. | Full rollback; pre-restore live state and revision remain active. |
| W12-A14 | Restore consent boundary | Restore archive with legacy consent metadata or stale authorization. | Consent metadata ignored/rejected; fresh live consent required; no sensor access enabled. |
| W12-A15 | Archive immutability | Restore from an archive, then compare source archive bytes/digest. | Source archive remains byte-identical; restore does not rewrite it. |
| W12-A16 | Handoff acknowledgement | Handoff to a second local test adapter. | Destination verifies subject/state revision/integrity and acknowledges before source marks completion. |
| W12-A17 | Handoff interruption/retry | Interrupt before destination acknowledgement, then retry. | Source remains recoverable; retry idempotent; exactly one authoritative owner; no split-brain state. |
| W12-A18 | Audit minimization | Inspect archive/restore/handoff audit events. | Only operation ID, archive ID, subject ID, outcome, and timestamp (plus explicitly approved minimal fields); no payload or raw media. |

## 5. Measurement protocol

Every executed test run reports:
1. Test ID, exact implementation commit SHA, fixture seed, command, dependency/environment versions, and exit code.
2. PASS / FAIL / BLOCKED / NOT RUN counts. Skipped and unexecuted cases are not passes.
3. Initial/final profile ID, identity digest, session state, state revision, and archive digest where applicable.
4. Operation count, denied-operation count, unexpected mutation count, cross-profile access count, raw-media sentinel hits, secret sentinel hits, outbound request count, and post-stop mutation count.
5. Per-operation latency median/p95/maximum and renderer frame-time/memory metrics as observations. No latency SLO is implied until an explicit target is approved.
6. Repetition count and mismatch count for repeated/deterministic tests.

Hard release gates:
- unauthorized modality activations = 0;
- cross-profile reads/writes = 0;
- identity mismatches accepted = 0;
- unauthorized mutations = 0;
- raw-media and secret sentinel hits in retained data = 0;
- unexpected outbound requests in offline tests = 0;
- post-kill-switch sensor reads/mutations = 0;
- corrupted or mismatched archives restored = 0;
- rollback failures = 0;
- unverified teardown success claims = 0.

## 6. Test execution and release gate

- Implement the controller, profile registry, consent adapter, archive/restore adapter, handoff adapter, and test instrumentation before claiming executable acceptance.
- Run focused Charon tests first, then the repository's supported full test command.
- Record exact commands, environment/dependency versions, exit codes, and test totals.
- PASS means the test executed and every assertion passed. FAIL means an executed assertion was violated. BLOCKED means implementation/adapter/dependency is absent. NOT RUN means no execution occurred.
- Acceptance requires every required case to execute and pass on declared supported hardware; all hard gates must be zero.
- CI must be tied to the exact branch head SHA. Unrelated historical failures must be reported separately and not attributed to this change.
- Hardware tests must use synthetic/non-identifying fixtures and explicitly authorized local devices. This contract does not authorize real-person capture.

## 7. Current blockers

1. **P0 — lifecycle controller absent in inspected code:** no canonical session state machine or deterministic adapter to test.
2. **P0 — profile identity isolation absent:** no established steve_young / steve_old / sophia namespace and archive boundary.
3. **P0 — consent and teardown unproven:** no modality-scoped consent gate, observable device-close acknowledgement, or tested kill switch.
4. **P1 — archive/restore implementation absent:** schema, allow-list, canonical serialization, integrity verification, atomic write, transactional restore, and rollback need implementation.
5. **P1 — local-only boundary unproven:** local imports do not prove zero egress; offline instrumentation is required.
6. **P1 — renderer claim unmeasured:** define target resolution and capture frame-time/memory/device metrics.
7. **P1 — existing avatar test reliability:** audit identified a source-level constructor/test mismatch in the existing quantum avatar test; this is not a test-run result and must be handled separately from Charon acceptance.

## 8. Non-claims

This document is a test contract only. It does not claim that the lifecycle controller, sensor adapters, persistent gyroid renderer, archive/restore layer, handoff protocol, consent system, or kill switch are implemented. It does not claim any runtime test, hardware test, or CI pass. Specification coverage is not implementation evidence.

**Release decision at contract creation: BLOCKED.** Implement the P0 controls, then execute the matrix and attach measured results to this exact branch.
