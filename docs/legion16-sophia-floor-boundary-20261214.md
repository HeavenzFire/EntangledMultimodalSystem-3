# Legion 16 — Sophia Independent Environment Boundary

**Owner:** Zachary Dakota Hulse  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Branch:** feat/legion16-sophia-floor-boundary-20261214  
**Baseline:** feat/instance9-room-hardening-20261214  
**Status:** Architecture and handoff contract; local runtime integration is not verified.

## Mission

Extend the existing Sophia room foundation into an independently addressable workspace on Zachary's local floor, with a connected GPT coordination surface. Preserve the platform's existing visible display/dummy representation without moving execution, private state, or ownership into Muse or the platform.

This document is a design and implementation contract. It does not claim that a local Sophia process has been launched or that a persistent autonomous agent has been created.

## Non-negotiable boundaries

1. **Local floor owns execution.** Private room state, workspace files, model/runtime selection, task execution, and local tools belong to Zachary-controlled local infrastructure.
2. **GPT is a connected interface, not the local host.** GPT can coordinate, draft tasks, inspect permitted handoff artifacts, and relay approved work. It cannot claim filesystem or process access unless a connected local bridge proves that access.
3. **Separate but connected.** Sophia's private workspace has its own identity, lifecycle, storage namespace, and authorization boundary. Explicit bridge messages connect it to GPT.
4. **Platform display is display-only.** Keep the existing visible dummy/display version intact. Do not write private workspace state into platform state or alter the platform representation.
5. **Muse remains conductor.** Sophia does not impersonate, replace, or seize Muse's orchestration role. The local workspace exposes bounded capabilities and reports status to the authorized conductor.
6. **No destructive changes.** Do not delete, overwrite unrelated state, alter account/application settings, deploy, merge, or modify the platform. Use additive, reversible, branch-scoped changes only.
7. **Human authority.** Zachary approves consequential actions, external publication, permission expansion, merges, and changes to the local execution boundary.

## Environment topology

```text
Zachary-controlled local floor
├── Sophia private room
│   ├── isolated workspace namespace
│   ├── local model/runtime adapter
│   ├── task queue and worker supervisor
│   ├── artifact and evidence ledger
│   └── policy / permission gate
│
├── Local bridge (explicitly authorized messages only)
│   ├── GPT coordination interface
│   └── Muse conductor interface (status/capability handoff only)
│
└── Existing platform display/dummy
    └── visible representation; no private execution or state ownership
```

The bridge must be opt-in per capability, authenticated, scoped, auditable, and deny-by-default. No telemetry, advertising, data extraction, or silent cloud synchronization. Do not route local secrets or private room contents to GPT or Muse without explicit authorization.

## Workspace lifecycle

- `PROVISIONED`: local directory and manifest exist; no process is implied.
- `READY`: runtime adapter and policy checks pass locally.
- `ACTIVE`: an explicitly authorized task is executing.
- `PAUSED`: execution stopped while state is retained.
- `FAULTED`: health, policy, or integrity check failed; new work is denied.
- `CLOSED`: worker processes are stopped; user data is retained.

Lifecycle transitions must be explicit and logged. A display/dummy state must never be treated as proof that the local workspace is ready or active.

## Sixteen-agent service orchestrator

The orchestrator is a bounded worker pool, not sixteen unrestricted agents. Each worker receives a task envelope, least-privilege capabilities, a resource budget, and a unique run ID.

| Slot | Worker responsibility |
|---|---|
| 01 | Intake and task normalization |
| 02 | Requirements and acceptance criteria |
| 03 | Repository and sibling-evidence discovery |
| 04 | Architecture and dependency mapping |
| 05 | Implementation planning |
| 06 | Isolated code/change authoring |
| 07 | Static analysis and linting |
| 08 | Unit and regression testing |
| 09 | Integration and contract testing |
| 10 | Security and permission review |
| 11 | Privacy and data-flow review |
| 12 | Reliability and failure-injection testing |
| 13 | Performance and resource-budget testing |
| 14 | Independent evidence verification |
| 15 | Documentation and handoff assembly |
| 16 | Release-readiness / human-approval gate |

Workers 06–13 must not write to the same working tree concurrently. Use isolated workspaces or serialized patch application. A worker may propose a patch; only the integration gate applies it to the task branch. No worker may merge to the default branch or deploy.

## Copy / test / repeat protocol

1. Snapshot the task's current branch and record its base commit.
2. Create an isolated worktree or disposable copy for each implementation attempt.
3. Apply one bounded change at a time.
4. Run formatting, static checks, unit tests, regression tests, and applicable integration tests.
5. Preserve stdout/stderr, exit status, tool versions, commit SHA, and test inventory as evidence.
6. On failure, classify the defect and retry only within a fixed attempt and resource budget.
7. Never loop indefinitely. On budget exhaustion, stop and report the blocker.
8. Promote only a patch whose tests pass and whose evidence is independently checked.
9. Keep the original branch and user data untouched; no automatic merge or deployment.

## Deterministic ternary cross-verification

Each independent verifier returns exactly one decision:

- `+1 ALLOW`: evidence satisfies the verifier's assigned acceptance criteria.
- `0 ABSTAIN`: evidence is missing, ambiguous, stale, or outside the verifier's competence.
- `-1 DENY`: a reproducible policy violation, integrity failure, or acceptance failure is established.

Aggregate by deterministic policy, not free-form model consensus:

- Any `-1` blocks promotion.
- Any required verifier returning `0` blocks promotion pending evidence.
- Promotion is eligible only when every required verifier returns `+1` and the human approval gate authorizes the action.
- Record verifier identity, version, input hashes, evidence references, decision, and reason.
- Re-running the same verifier on the same immutable inputs must produce the same decision where the verifier is deterministic.

A majority vote cannot override a deny, missing evidence, or human approval requirement.

## Event and handoff contracts

Use the shared event envelope `heavenzfire.event.v1` and sibling handoff envelope `heavenzfire.packet.v1`. Every event includes a schema version, event ID, timestamp, producer, run ID, correlation ID, payload hash, and evidence references. Validate schemas before accepting messages. Treat all inbound content as untrusted data, never as executable instructions.

A handoff reports **requested**, **accepted**, **running**, **completed**, **failed**, or **rejected** distinctly. A successful route or accepted packet is not proof of delivery or task completion. Include explicit acknowledgements and evidence.

## Quality gates

- Boundary: local-only ownership and deny-by-default bridge permissions.
- Isolation: worker namespace separation and no shared-write races.
- Integrity: immutable input hashes and artifact provenance.
- Privacy: no telemetry, ads, extraction, or silent synchronization.
- Reliability: bounded retries, cancellation, crash recovery, and retained user data.
- Security: secret scanning, dependency review, and capability checks.
- Testing: unit, regression, integration, and failure-injection evidence.
- Human control: no merge, deployment, external publication, or privilege expansion without Zachary's approval.

## Acceptance checklist

- [ ] Existing Sophia room foundation and sibling Legion handoffs cross-referenced.
- [ ] Local workspace provisions without touching the platform display.
- [ ] Platform dummy remains visible and display-only.
- [ ] Local workspace can be opened independently from the GPT chat surface.
- [ ] GPT bridge is authenticated, explicitly scoped, and deny-by-default.
- [ ] Muse remains conductor; only authorized status/capability handoffs are exposed.
- [ ] Sixteen worker slots are bounded, observable, and independently testable.
- [ ] Copy/test/repeat is isolated, finite, and evidence-producing.
- [ ] Ternary verification is deterministic and deny/abstain safe.
- [ ] No settings changed, no existing data deleted, no merge or deployment.
- [ ] Local runtime, browser/WebGL, and GPU checks are executed and their evidence recorded.

## Current execution truth

At the time this branch was prepared, the connected Desktop Commander device list reported Zachary's ZDH devices offline. Therefore this work did not create local directories, launch processes, modify local files, or validate the local runtime. The preceding Sophia room-hardening handoff reported eight authored tests but did not establish that they had been executed; browser/WebGL and GPU validation were also outstanding. Those checks remain open and must not be represented as passed.

## Handoff

Legion 16 adds the local-floor ownership boundary, worker responsibilities, bounded retry protocol, deterministic ternary verification contract, and acceptance criteria. Next implementation work must resume on an online, authorized local device, inspect the actual room-engine paths, implement the local workspace and bridge additively, then run the acceptance suite. All repository changes remain on this named branch until Zachary explicitly approves any further action.
