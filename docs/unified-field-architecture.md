# HeavenzFire Unified Field — Runtime Architecture v1

**Continuity:** `HF-SOPHIA-ROOM-20261213-V1`  
**Status:** Normative integration design; adapters remain independently merge-gated.  
**Default posture:** local-first, no telemetry, no ads, no media recording/upload, deny-by-default egress.

## 1. Architectural decision

Unified Field is one governed runtime with multiple independently testable components. It is not a collection of applications that share a label. The composition root owns lifecycle, capability grants, the canonical event stream, state projections, and release gates.

The system has two execution planes:

1. **Experience plane (browser / Three.js):** room, camera rig, avatar, input, physics, navigation, object registry view, PBR materials, webcam display, voice capture/playback, HUD and overlays.
2. **Local control plane (local host):** integration runtime, agent scheduler, policy/consent authority, event/state coordinator, append-only evidence ledger, memory bridge, persistence, local model adapters, observability and release evidence.

The planes communicate through a same-origin loopback gateway with exact-origin checks, per-session capability tokens, bounded payloads, CSRF protection and no wildcard CORS. Where possible, modules in the same process use direct typed adapters. Python workers use supervised stdio JSON-RPC or a narrowly scoped local adapter. PeerLink is an explicitly enabled remote transport, never a default route. No cloud dependency is required for core operation.

**Browser boundary:** camera and microphone streams stay in the browser process by default. Video is rendered directly to a Three.js texture; raw frames are not sent to the control plane. Audio may be passed to an explicitly consented local speech adapter; it is not recorded or persisted by default.

## 2. Six planes and ownership

| Plane | Owner | Responsibilities |
|---|---|---|
| Presentation | Room composition root | Three.js scene, renderer, camera rig, HUD, overlays, accessibility |
| Embodiment | Avatar + input + physics + navigation | Pose, locomotion, collision, interactions, object transforms |
| Presence | Webcam + voice + spatial audio | Explicit media permissions, local stream lifecycle, speech and visemes |
| Intelligence | Dialogue + memory + agent orchestrator | Task planning, local inference adapters, scoped memory retrieval |
| Governance | Security + consent + consensus + ledger | Identity binding, capabilities, policy decisions, quorum, immutable receipts |
| Assurance | Test harness + observability + release | Cross-component tests, independent adversarial review, reproducible evidence |

Each component has one authoritative owner for its own domain. Other components consume read-only snapshots or submit commands; they do not mutate another component's internal state.

## 3. Canonical state model

The canonical state is a revisioned projection rebuilt from accepted events. It is partitioned by bounded aggregate, not one giant mutable object:

- `session`: session ID, participant presence, runtime lifecycle, logical clock.
- `world`: room geometry revision, environment, object registry revision.
- `embodiment`: avatar pose, locomotion mode, active input source, physics tick.
- `media`: camera/microphone permission and lifecycle metadata only; never media bytes.
- `conversation`: turn IDs, dialogue state, speech activity, interruption state.
- `memory`: references to consented memory records and retrieval provenance, not raw memory contents.
- `governance`: current capabilities, consent grants/revocations, policy decisions, quorum outcomes.
- `evidence`: ledger head, event sequence, artifact hashes, verification attestations.
- `agents`: worker status, task leases, budget, result/evidence references.

Every aggregate has `revision`, `last_event_seq`, and a schema version. State changes are commands -> policy evaluation -> validated event -> single-writer reducer -> new immutable snapshot. No component writes the projection directly. Concurrent commands use expected-revision compare-and-swap; stale writes are rejected and re-evaluated.

## 4. Event and command contracts

The JSON Schema in [contracts/event-envelope-v1.schema.json](contracts/event-envelope-v1.schema.json) is the language-neutral event envelope. All runtimes must validate against it before accepting an event.

### Event invariants

- Event IDs are globally unique within a deployment; duplicate IDs are idempotently rejected.
- Sequence numbers are strictly increasing per ledger stream.
- Logical clocks order causality; wall-clock timestamps are informational and never establish trusted chronology.
- `correlation_id` joins one user action across components; `causation_id` identifies the immediate parent event.
- Payloads are bounded, typed by event name, and contain no credentials, raw camera frames, raw microphone buffers, or unredacted secrets.
- Every event carries a data classification and any required consent/capability references.
- Evidence artifacts are content-addressed by SHA-256; the event stores references and digests, not unbounded binary payloads.
- Producer labels are not authentication. The composition root binds producer IDs to an authenticated process/principal.

### Command contract

A command is a request, not a state mutation:

```ts
type CommandV1 = {
  schema: "heavenzfire.command.v1";
  command_id: string;              // UUID
  idempotency_key: string;
  session_id: string;
  aggregate: { type: string; id: string };
  expected_revision: number;
  actor: { principal_id: string; component_id: string };
  capability: { name: string; resource: string; consent_ref?: string };
  operation: string;
  payload: Record<string, unknown>;
  deadline_ms: number;
  correlation_id: string;
};
```

The command gateway authenticates actor, checks capability and consent, validates payload/schema and budget, then either rejects with a structured decision or commits one or more events. Denials and abstentions are also evidence events, with sensitive values redacted.

## 5. Component interface contract

Every component adapter exposes the following lifecycle and interaction surface. This is the common contract across JavaScript and Python; language-specific wrappers may differ but semantics must not.

```ts
interface UnifiedComponent {
  spec: {
    id: string; version: string;
    requires: string[];
    provides: string[];
    consumesEvents: string[];
    emitsEvents: string[];
    capabilities: string[];
    dataClasses: string[];
    timeoutMs: number;
  };
  start(ctx: ComponentContext): Promise<void>;
  health(): Promise<ComponentHealth>;
  invoke(operation: string, command: CommandV1): Promise<ComponentResult>;
  onEvent(event: EventEnvelopeV1): Promise<void>;
  snapshot(): Promise<Readonly<unknown>>;
  stop(reason: "shutdown" | "rollback" | "fault"): Promise<void>;
}
```

Rules:
- Dependency graph is validated and topologically sorted before side effects.
- Start is bounded; readiness is checked after every start.
- A failed start rolls back already-started components in reverse order.
- Calls to non-READY components, undeclared operations, expired grants or over-budget work fail closed.
- Shutdown attempts every component in reverse dependency order.
- Health is `healthy | degraded | failed | unknown`; absence of telemetry is UNKNOWN, never green.
- Components may not create background workers, open devices, access files, or open sockets during registration.

## 6. Domain contracts and event ownership

| Component | Owns | Required events / operations |
|---|---|---|
| Room engine | Scene, renderer lifecycle, fixed-step tick, camera rig | `room.started`, `room.tick`, `room.snapshot`, `room.disposed`; `advance`, `resize`, `snapshot` |
| Avatar controller | Rig, pose, locomotion state | `avatar.pose.changed`, `avatar.mode.changed`; `setInput`, `setPose`, `snapshot` |
| Input devices | Input-source arbitration and normalized controls | `input.sampled`, `input.source.changed`; `acquire`, `release` |
| Physics | Fixed-step bodies, collision contacts, interaction constraints | `physics.step.completed`, `physics.contact`; `step`, `resolveMotion` |
| Navigation | Navmesh revision, path and steering result | `navigation.path.updated`, `navigation.blocked`; `findPath`, `steer` |
| Object registry | Object identity, lifecycle, custody/provenance | `object.registered`, `object.transitioned`; `register`, `transition`, `reconcile` |
| Materials | Material presets, shader reservations and release | `material.admitted`, `material.fallback`; `create`, `reserve`, `release` |
| Webcam | Device permission and MediaStream lifecycle | `media.camera.state`; `request`, `attachDisplay`, `disconnect` |
| Voice | Microphone lifecycle, VAD, speech adapters, visemes, spatial output | `media.microphone.state`, `voice.activity`, `dialogue.transcript.partial/final`; `listen`, `speak`, `interrupt`, `stop` |
| Dialogue | Turn arbitration, context assembly, interruption | `dialogue.turn.started/completed/interrupted`; `submitTurn`, `bargeIn` |
| Memory | Consented durable memory records and signed checkpoints | `memory.record.created/revoked`; `append`, `retrieve`, `attest`, `replay` |
| Persistence | Versioned snapshots and migration | `state.snapshot.saved/migrated`; `load`, `save(expectedRevision)` |
| Security/consent | Principal binding, policy, grants and revocations | `security.decision`, `consent.granted/revoked`; `authorize`, `grant`, `revoke` |
| Consensus/governance | Captured electorate, votes, quorum, dissent, commit receipt | `governance.proposed/voted/finalized`; `propose`, `vote`, `finalize` |
| Ledger | Ordered accepted events, integrity chain and receipts | `ledger.appended/checkpointed/verified`; `append`, `verify`, `replay` |
| Agent orchestrator | Task DAG, leases, budgets, retries, worker routing | `agent.task.queued/leased/completed/failed`; `dispatch`, `cancel`, `collect` |
| Evidence/observability | Redacted metrics, traces, artifacts, test receipts | `evidence.artifact.registered`, `validation.completed`; `record`, `export` |

## 7. Evidence, memory, and ledger are separate

Do not collapse these into one database abstraction:

- **Event ledger:** canonical ordering and tamper-evident record of accepted state transitions.
- **Memory Bridge:** consented long-lived contextual records, causal versions, signatures and retrieval.
- **KARMA evidence ledger:** exhibits, custody, redaction and accountability case records.
- **Reflection journal:** encrypted private reflections with purpose-bound consent and independent retraction review.
- **Persistence snapshots:** fast, versioned state checkpoints; never the sole source of truth.
- **Observability:** bounded local operational metrics/traces; not a second source of semantic truth.

All use the common event envelope and evidence references. Domain stores remain separate and are joined by event ID, aggregate revision, correlation ID and content hash. Hash chaining alone does not prove authorship or prevent a full rewrite; signed checkpoints require trusted key distribution and independent anchoring.

## 8. Security and authority

The security gate is upstream of every privileged action:

1. Authenticate principal/process identity.
2. Evaluate deterministic policy: `-1 DENY`, `0 ABSTAIN`, `+1 ALLOW`. No matching allow means ABSTAIN; explicit deny dominates.
3. Validate capability scope, resource, purpose, expiry and revocation.
4. Require explicit human approval for camera, microphone, memory write/export/retraction, peer connection, file access and external egress.
5. Append decision evidence before granting the capability.
6. Enforce the capability at the OS/browser/tool boundary, not merely in UI code.
7. Revoke on disconnect, expiry, fault or user action; verify device tracks and handles are actually closed.

No agent may grant itself authority, alter its own verifier, approve its own proposal, or write to another component's store. Consensus is a governance workflow over authenticated voters; it is not a claim of Byzantine fault-tolerant distributed consensus.

## 9. Agent packet and independent validation

Agent work uses typed `heavenzfire.packet.v1` packets with:
- packet ID, parent packet, task ID, component ID/version and source commit;
- proposal/diff and declared dependencies;
- capability requirements and threat assumptions;
- tests, commands, runtime versions and raw result artifacts;
- known limitations and unverified claims;
- content hashes for every artifact.

Roles remain separated: builder proposes; verifier reproduces; adversary attempts counterexamples; documenter records; coordinator approves/commits. A worker's own test report is evidence of execution, not independent verification.

## 10. Validation gates

| Gate | Required measurement | Release rule |
|---|---|---|
| G0 Contract | Schema validation, API compatibility, dependency graph | Zero contract violations |
| G1 Unit | Deterministic component tests, edge cases, property tests | All required tests pass |
| G2 Integration | Room+avatar+input+physics+navigation+objects+materials | Shared revision/tick; no duplicate owners |
| G3 Presence | Explicit webcam/mic permission, stream display, stop and track-ended verification | No capture before consent; all tracks ended after stop |
| G4 Intelligence | Voice -> dialogue -> policy -> local model -> memory reference -> speech | Local adapters only; interruption and consent tested |
| G5 Governance | Deny/abstain/allow, quorum, dissent, replay, signed checkpoints | No self-approval; stale/duplicate/tampered events rejected |
| G6 Security | Browser network audit, OS egress deny, CSP, dependency and secret scan | Zero unexplained outbound requests; zero secrets |
| G7 Resilience | Crash/restart, torn writes, replay, rollback, offline operation | Deterministic recovery or explicit fail-closed state |
| G8 Performance | Frame-time p50/p95/p99, memory, CPU/GPU, queue latency | Measured against hardware-specific budgets |
| G9 Release | Clean checkout, deterministic build, hashes, SBOM/rights evidence, independent sign-off | All evidence attached; coordinator approval required |

Required cross-validation scenarios:
- A denied camera grant never produces a live stream; late permission after cancellation is stopped.
- A stale avatar pose cannot overwrite a newer world revision.
- Navigation and physics agree on collision/blocked movement.
- Object registry transitions are reflected in world snapshots and ledger events.
- Dialogue barge-in stops speech output and microphone capture according to policy.
- Revoked memory consent blocks retrieval/export/write as applicable and leaves an auditable revocation event.
- A tampered ledger, stale checkpoint, duplicate command, or quorum shortfall blocks commit.
- Agent retries create new attempt IDs; failed attempts remain immutable.
- No module can bypass the security gate by calling a provider or filesystem directly.
- Offline restart reconstructs the same accepted state from ledger plus verified snapshot.

## 11. Current integration truth and remediation

The repository has many useful component branches and draft PRs, but they are not yet one integrated runtime. The component PRs mostly target `main`; the physics PR #259 targets the earlier room milestone branch. The room-engine, webcam-pipeline and voice-presence branches exist separately from the earlier M001 implementation. Their existence and unit-test claims do not prove that they run together.

Specific corrections:
- The earlier M001 room's capsule avatar is a bootstrap placeholder. Replace it with Agent 2's articulated rig; do not maintain two avatar implementations.
- The earlier webcam wrapper is superseded by the dedicated WebcamPipeline lifecycle and verified shutdown report.
- Use the dedicated RoomEngine as sole scene/clock/camera owner; remove duplicate renderer loops and camera ownership from feature adapters.
- Wire the VoiceController to the same avatar viseme API and room AudioListener; do not invent a second voice or animation loop.
- Do not treat Memory Bridge, transition ledger, KARMA, reflection journal and snapshot persistence as interchangeable stores.
- Python and JavaScript components need explicit host adapters; do not assume they can share in-memory objects.
- Local test claims in PR descriptions are not equivalent to CI results or independent browser/device measurements.

## 12. Definition of done

Unified Field is integrated only when a clean checkout can start the composition root, load the room, move the articulated avatar through the shared input/physics/navigation state, display an explicitly authorized local webcam feed, run consented local voice I/O, persist and replay state, enforce policy and quorum, and produce a verifiable evidence package. Every feature has a component owner, contract version, test result, measured runtime result and independent reviewer. Until then, report the exact gate as pending rather than claiming "unified".
