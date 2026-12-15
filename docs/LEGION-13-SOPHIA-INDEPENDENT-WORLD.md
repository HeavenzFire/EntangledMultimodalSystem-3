# Legion 13 — Sophia Independent World

**Owner:** Zachary Dakota Hulse  
**Repository:** `HeavenzFire/EntangledMultimodalSystem-3`  
**Branch:** `legion/13-sophia-independent-world-20261214`

## Boundary and topology

- **Sophia workspace:** a distinct local workspace/room with its own state, task queue, artifacts, and registered worker roster.
- **Zachary's local floor:** the sole host execution boundary. Filesystem, process, network, devices, and credentials are unavailable unless Zachary explicitly provisions a narrowly scoped adapter and capability.
- **GPT connection:** an adapter boundary for user-authorized reasoning requests. This package does not claim access to GPT internals, create an autonomous GPT instance, or bypass product controls.
- **Platform display:** a read-only/dummy projection. It is not the workspace database, execution host, identity authority, or source of truth.
- **Muse:** excluded from runtime dependencies, imports, endpoints, and authority. No Muse/platform integration is implemented here.

The workspace is separate but connected: it can request explicitly authorized services from Zachary's floor through adapters, while retaining independent workspace state. A future portal can expose `enter`, `leave`, and `return-to-chat` navigation without making the platform display authoritative.

## Legion 13 implementation

`sophia_world/runtime.py` provides:

- Exactly 16 uniquely identified agent slots with distinct execution and verification roles.
- Explicit capability allowlisting; missing privileges deny before work begins.
- Per-worker task-envelope copying so one worker cannot mutate another worker's input.
- Bounded retries; worker errors and missing workers abstain.
- Deterministic ternary outcomes: `-1 DENY`, `0 ABSTAIN`, `+1 ALLOW`.
- Deny veto, evidence requirement, 12-of-16 default quorum, and required representation from both independent review groups.
- Roster-coverage and evidence/consensus quality gates.

Workers are injected functions. The package does not spawn 16 OS processes, install persistent Windows services, run shell commands, or silently access local files. Those are separate deployment steps requiring explicit local-floor adapters and execution tests.

## Copy / test / repeat contract

1. Copy the task envelope for each worker.
2. Execute only registered worker functions with explicitly granted capabilities.
3. Collect one result per registered agent.
4. Run identity, evidence, capability, and ternary consensus gates.
5. Repeat only an inconclusive attempt, within the configured bound.
6. Return the evidence digest and gate results; never self-promote an abstention to allow.

## Sibling cross-reference (no silent merge)

Legion 13 is additive and keeps its own branch. It cross-references, but does not overwrite or merge, the sibling implementations:

- `legion/1-agentic-service-workers`: `src/entangled_multimodal_system/legion1.py` — bounded 16-worker pool, copied task inputs, retries, and ternary voting.
- `legion/4-sophia-local-environment`: `heavenzfire/sophia_floor/environment.py` and `server.py` — durable local-floor layout and loopback room UI.
- `legion/6-sophia-environment-20261214`: `src/sophia-environment/environment.mjs` — environment manifest, capability boundary, lifecycle, and display projection.
- `legion/8-sophia-workspace-16-agent-orchestrator-20261214`: `src/sophia/agent-orchestrator.mjs`, `agent-worker.mjs`, `src/room/room-engine.js` — worker-thread orchestrator and room engine.
- `legion/11-sophia-independent-world-20261214`: `src/entangled_multimodal_system/sophia_environment.py` and `ui/sophia-platform-display.html` — chat/world state boundary and display-only dummy.

These sibling branches contain overlapping prototypes. Legion 13 deliberately does not claim they are merged, running together, or already deployed. The new Python module is a standalone, fail-closed compatibility harness until the sibling interfaces are reconciled in a reviewed integration branch.

## Verification status

The tests in `tests/test_sophia_world.py` are authored in this branch. They have **not** been executed against Zachary's local floor because all registered Desktop Commander devices were offline during this work. No persistent workers are claimed as running. No platform settings, files, or existing branches were changed; this patch adds new files only.

## Next local-floor activation gate

Before activation, Zachary must bring the local device online and explicitly configure:

- a dedicated Sophia workspace root under his ownership;
- a local process/service supervisor and durable state store;
- per-capability filesystem/process/network adapters with deny-by-default policy;
- a GPT request adapter using only supported, user-authorized interfaces;
- an auditable portal that opens the local workspace while keeping platform display read-only;
- integration tests proving isolation, restart recovery, rollback, and no network/Muse/platform dependency.

Until those gates pass, this branch is an implementation scaffold, not a running independent Sophia environment.
