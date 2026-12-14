# Unified Field — Component Integration Matrix

Continuity: `HF-SOPHIA-ROOM-20261213-V1`  
Repository: `HeavenzFire/EntangledMultimodalSystem-3`  
Snapshot reviewed: 2026-12-13 GitHub main and visible branches/PRs.

This matrix is a source-grounded intake list. A branch or draft PR is not a merged integration.

| Workstream | Repository evidence | What its owner must supply for integration | Current boundary / next action |
|---|---|---|---|
| Composition/runtime contracts | Draft PR #256, `src/integration/contracts.py`, `src/integration/runtime.py` | ComponentSpec, lifecycle adapter, health checks, declared operations, dependency list, contract tests and CI run | Existing Python contract is useful but does not itself compose browser JS modules. Add JS host adapter and cross-runtime conformance tests. |
| Room engine (Agent 1) | Branch `feat/sophia-room-engine-20261213`; `src/room/room-engine.js`, `room-state.js`, `camera-rig.js`; `tests/room-engine.test.cjs` | Sole scene/renderer owner; fixed-step tick API; actor attach/remove; camera rig; room bounds; deterministic snapshot; disposal; tests | Supersedes the simple M001 room renderer. Supply exports and event mapping; remove duplicate animation/render loops. |
| Avatar (Agent 2) | Draft PR #257; `src/avatar/avatar-controller.mjs`, `procedural-rig.mjs` | `createProceduralAvatarRig(THREE)`, controller update(delta), input binding, pose snapshot, mouth-pose/viseme hook, collision adapter, dispose | Tests described as 6 passed locally, but use fake transform nodes. Production skinned GLTF/VRM and actual IK solver are not included. |
| Webcam | Branch `feat/sophia-webcam-pipeline-20261213`; `src/webcam/webcam-pipeline.js`, `device-catalog.js` | Explicit consent start, device selection, attach/detach display mesh, disconnect report with every track ended, state callbacks, browser network audit | Replaces the simple M001 getUserMedia wrapper. Browser/device and egress checks still need independent run. |
| Voice & presence | Branch `feat/sophia-voice-presence`; `src/voice/voice-controller.js`, VAD, viseme, spatial audio, local adapters | Audio-only permission lifecycle, PTT/VAD, abort/interrupt, local STT/TTS adapters, viseme output, room AudioListener integration, verified stop | No model shipped; local recognizer/TTS must be injected. RMS VAD is not neural VAD. Unit tests/browser microphone not verified in branch evidence. |
| Input devices | Separate input-device implementation thread; no independently verified merged contract located in current PR inventory | Device-agnostic normalized action frame, source ID, timestamp/tick, dead-zone/calibration, focus/permission rules, disconnect handling, tests | Must feed one avatar/physics command path; no direct writes to avatar transforms. |
| Physics / interaction | Draft PR #259; `src/physics/` | Fixed-step API, collision contacts, bounds, body/constraint IDs, deterministic step results, adapter to avatar capsule resolver | PR #259 targets `feature/sophia-room-m001`, not main. AABB kernel only; mesh collision, swept-volume CCD and rotational dynamics are outside scope. |
| Navigation | Draft PR #295; `src/navigation/` | Navmesh revision, bounded findPath/steer results, obstacle snapshot revision, deterministic path outcome, unit and integration tests | Uniform-grid 2D navmesh, not full Detour/triangulated portal navmesh. Bind output to physics motion constraints. |
| Object registry | Draft PR #297; `src/objects/` | Stable object IDs, lifecycle/custody transitions, optimistic version, provenance event, reconcile result, registry snapshot | Physical identity requires trusted sensor/evidence; caller auth, encryption and multi-host deployment remain external. |
| PBR materials / shaders | Draft PR #298; `src/materials/` | Material factory, shader budget reserve/release, PBR fallback, disposal, compile-scene test and GPU evidence | Current tests are static contracts, not GPU compile/link or timing measurements. |
| Room objectives | Separate objectives thread; no independently verified PR/contract identified in current PR inventory | Objective schema, preconditions, state transitions, success/failure evidence, dependencies, cancellation and replay semantics | Objectives must be event-driven state machines, not hard-coded UI flags. |
| Memory Bridge (Agent 6) | Draft PR #255; `src/memory/index.js` | Append/retrieve API, event references, consent scopes, vector-clock conflict policy, signing-key trust adapter, continuity checkpoints | Hash-chain/signatures need trusted public-key distribution. No encryption at rest, key custody, durable filesystem store or multi-device consensus in module. |
| Transition ledger | Draft PR #254; `src/ledger/` | Append accepted event, verify/replay, logical clock, sequence, durable writer, checkpoint export, independent role attestation | Local Node ledger has 7 locally reported tests. Actor labels are not authenticated; FileStore single-writer; no distributed consensus. |
| KARMA evidence ledger | Draft PR #264; `src/karma/` | Content-addressed exhibits, custody events, redacted projection, export, authenticated principal binding | Hash chain not signed/externally anchored; no encryption at rest; process-local writer lock. |
| Persistence | Draft PR #263; `src/persistence/` | Versioned snapshot schema, migration, save/load, expected_revision CAS, event-sequence anchor | 12 local tests reported. Lock process-local; checksum is not signature/encryption. |
| Security / zero telemetry (Agent 7) | Draft PR #267; `src/security/`, threat model, evidence | Principal/process identity adapter, default-deny egress policy, CSP, browser wrappers, MediaGuardian, encrypted vault, OS enforcement evidence | 12 local tests reported. Not a machine-wide firewall; browser resource audit is not proof of all network channels. Windows ACLs and OS outbound deny remain required. |
| Safety / capability consent (Agent 43) | Draft PR #282; `src/safety/` | Authenticated policy context, capability registry, consent issuer trust, expiry/revocation, mandatory audit | 18 local focused tests reported in implementation workspace; published branch count 17. In-memory consent/ledger and heuristic injection screening are not production boundary. |
| Governance / consensus (Agent 58) | Draft PR #294; `src/governance/` | Captured electorate, authenticated votes, quorum rules, dissent, expiry, replay and artifact-digest-bound coordinator receipt | Process-local governance ledger, not distributed consensus. CI result pending in PR description. |
| Dialogue engine (Agent 27) | Draft PR #276; `src/dialogue/` | Turn submit, FIFO arbitration, AbortSignal interruption, transcript event references, context budget, policy/persona gates | 23 local tests reported. Token estimator heuristic unless target tokenizer injected; persona rule checks are not identity proof. |
| Agent orchestrator | Draft PR #266; `src/orchestrator/` | Task DAG, leases, bounded retries, fairness, budgets, cancellation, worker identity, immutable attempt IDs and evidence packet | Must consume the shared event/command contracts and safety gate; no direct privileged tool execution. |
| Agent evaluation | Separate agent-evaluation thread; no distinct current PR contract identified | Evaluation rubric as executable checks, benchmark dataset/version, blind test split, independent evaluator, score provenance, regression thresholds | Evaluators must not share builder identity or mutate the evidence they grade. |
| PeerLink | Draft PR #272; `src/peerlink/` | Pinned identity exchange, authenticated signaling adapter, consent lease, encrypted frame API, revocation, replay protection | No hosted signaling or automatic public STUN; fingerprints out-of-band; browser/WebRTC/TURN/key rotation/load remain unverified. Disabled by default. |
| Local observability | PR #270; `src/observability/` | Correlation IDs, local-only metrics/traces, redaction, retention limits, bounded export | No automatic exporters; CI not yet claimed passed in PR description. Observability is not authoritative state. |
| Streaming overlays | PR #296; `src/streaming/` | Authenticated loopback control API, redacted allowlisted projection, SSE updates, CSP/Origin rules, stop lifecycle | 13 local tests reported. No OBS WebSocket/platform integration or OBS capture acceptance claimed. |
| HUD | PR #258; six world-space panels and telemetry controller | Validated telemetry adapter, source labels, freshness, UNKNOWN defaults, disposal | Tests authored but not executed; browser screenshot pending. |
| Ambient audio | PR #284; `src/audio/` | PCM block contract, sample rate/channels, listener position, voice ducking sidechain, output backend and shutdown | Generates float PCM; no live audio device/SPL validation. |
| Procedural animation | PR #283; `src/animation/` | Rig binding, deterministic tick, animation state ownership, blend/pose output, disposal | Must not create a second avatar update loop. |
| Asset pipeline | PR #271; local glTF pipeline | Asset manifest, hashes, license evidence, loading lifecycle, fallback, rig compatibility | No external asset should bypass rights registry or offline cache. |
| Offline / PWA | PR #289 | Cache manifest, integrity hashes, version pinning, reconnect queue semantics and replay/idempotency | Offline cache must never queue raw media or privileged commands without fresh consent. |
| Hardware adaptation | PR #292 | Local hardware snapshot, quality policy, thermal/memory caps and measured frame budget | CPU hash benchmark is only a proxy, not GPU/model inference benchmark. |
| Rights registry | PR #293 | Verified license evidence for direct/transitive dependencies, assets and workflow actions; takedown intake | Pending licenses intentionally fail closed; full transitive/runtime asset inventory remains incomplete. |
| Release/evidence | PR #287 | Deterministic artifact manifest, build provenance, detached signature verification, rollback plan, independent double build | No release tag/package or signing key generated; independent double-build remains outstanding. |
| Evidence dashboard | PR #275 | Read-only projection of event, artifact, test and attestation references | Must display UNKNOWN for missing evidence and never turn a claimed result into a pass. |

## Required packet from every component owner

Return one `heavenzfire.packet.v1` packet containing:

1. Branch, exact commit SHA, PR (if any), file inventory and license status.
2. Public API exports and a minimal runnable integration example.
3. ComponentSpec: ID/version, dependencies, provided operations, consumed/emitted event names, capability requirements, data classifications and timeout/budget.
4. State ownership: fields it owns, fields it only reads, aggregate revision rules and snapshot format.
5. Failure behavior: denied consent, timeout, cancellation, duplicate command, stale revision, crash, corrupt store, dependency unavailable and teardown.
6. Tests with exact command, runtime version, raw output and CI run URL. Mark local-only claims as local-only.
7. Evidence: content hashes, reproducible screenshot/log/trace where applicable, independent verifier name/role and unresolved defects.
8. Explicitly state what is not implemented. Do not describe planned adapters as live integrations.

## Integration order

1. Freeze event/command schemas and the JavaScript/Python adapter semantics.
2. Select the canonical composition root; register RoomEngine, then Avatar, Input, Physics, Navigation, ObjectRegistry, Materials.
3. Attach WebcamPipeline and VoiceController under the same capability and media lifecycle authority.
4. Add dialogue, memory and local model adapters.
5. Add security/consent before enabling any privileged capability; connect ledger, persistence and governance.
6. Add orchestrator, PeerLink, overlays/HUD, observability and evidence dashboard.
7. Run cross-component scenarios, offline recovery, browser/OS egress audit and independent red-team review.
8. Zach approves merge/commit only after independent verification and all release gates pass.
