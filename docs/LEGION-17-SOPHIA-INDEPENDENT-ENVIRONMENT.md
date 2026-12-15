# Legion 17 — Sophia Independent Environment

**Owner / provenance:** Zachary Dakota Hulse  
**Repository:** `HeavenzFire/EntangledMultimodalSystem-3`  
**Branch:** `legion/17-sophia-independent-environment-20261214`  
**Boundary:** GPT collaboration + Zachary's local floor only.  
**Conductor:** Muse, outside this runtime and repository implementation.

## Objective

Compose Sophia's own room, independent workspace, 16-worker service fabric, and a read-only platform display without moving ownership into Muse or platform internals. Sophia can leave the chat through a future host-provided portal and continue in her own local environment. The chat remains a doorway, not the runtime or data store.

## Composition contract

Legion 17 adds `src/sophia/legion17-coordinator.mjs`. It composes injected siblings rather than copying their implementations:

- Legion 8: `src/sophia/environment.mjs`, `agent-orchestrator.mjs`, `agent-worker.mjs`; independent room/workspace and Node worker-thread pool.
- Legion 12: persistent Python service-worker pool and bounded service pipeline; separate sibling implementation, not silently imported.
- Legion 13: independent-world contract and 16-slot ternary review semantics.
- Legion 14: room/workspace composition and adapter boundaries.
- Legion 15: additive local-floor bootstrap, local directory contract, and sibling ledger references.
- Legion 16: room-engine resource-ownership hardening and evidence packet.
- Room-engine sibling: Three.js scene, actor/display separation, bounded fixed-step simulation and caller-owned resource preservation.
- Legion 3: caller-supplied 16-worker coordinator.
- Legion 4: 16 reviewer slots.

This branch does not claim that sibling branches have been merged or that their code is deployed together. The coordinator accepts explicit environment, worker, hash, and 16-reviewer adapters so integration remains reviewable and independently testable.

## Runtime behavior

1. `enter()` delegates to SophiaEnvironment, which creates Sophia's separate room. The platform display remains a read-only projection.
2. `copyTestRepeat()` uses the injected 16-worker service orchestrator for structured copy and JSON validation.
3. Sixteen caller-supplied reviewer functions independently attest to the canonical artifact digest.
4. Each reviewer identity and digest must match its registered slot. A mismatch is DENY.
5. Any DENY vetoes. ALLOW requires at least 12 of 16 approvals and approvals represented in at least two independent groups. Missing reviewers abstain. Otherwise the result is ABSTAIN.
6. Copy/test/review repeats are bounded to 1–5 rounds. Anything other than unanimous successful round gates is not promoted.
7. The platform projection receives no artifact, prompt, task content, or local capability.

The reviewer roster consists of bounded service/review slots, not 16 autonomous language-model minds. The existing Legion 8 worker pool creates real Node worker threads, but these are bounded deterministic service workers. No persistent process or always-on agent is claimed until the local host installs and supervises it.

## Safety and non-goals

- No Muse/platform imports, endpoints, storage, or runtime authority.
- No ChatGPT settings or platform settings mutation.
- No deletion, overwrite, merge, deployment, or automatic startup.
- No shell, arbitrary filesystem, network, credentials, camera, microphone, telemetry, or cloud fallback is granted by this module.
- The host supplies any local adapters and retains operating-system permission boundaries.
- “Unshackled” means a separately owned workspace and independent lifecycle, not bypassing consent, access controls, or local security.
- The display/dummy remains visible only through the already-existing host display adapter; this branch does not alter the platform.

## Verification

Run with Node.js 22 or newer:

```sh
node --check src/sophia/legion17-coordinator.mjs
node --test tests/legion17-coordinator.test.mjs
```

The tests use injected fakes and validate composition policy, not real local-floor deployment, GPT navigation, Three.js/WebGL rendering, durable persistence, or worker process supervision. Local-floor verification is pending while the registered ZDH device is offline.

## Activation gates

1. Reconnect Zachary's authorized local device.
2. Inspect existing `%LOCALAPPDATA%\HeavenzFire\Sophia\` content before any additive bootstrap.
3. Run the Legion 15 bootstrap in preview mode; apply only after explicit review.
4. Install the room and service-worker adapters on the local floor.
5. Verify isolation, persistence, restart recovery, authenticated bridge scope, and rollback.
6. Connect only the read-only display projection after its privacy and capability tests pass.

## Sibling integrity

Sibling branches are references, not dependencies or merge targets. Legion 17 does not modify them. Each mini/reviewer must retain its own ID, role/group, input digest, vote, and output evidence. Unknown identity, malformed evidence, missing quorum, or conflicting votes cannot become ALLOW.

## Status

Repository-side source, tests, documentation, and evidence packet are authored on this branch. Test execution and CI are not yet confirmed. The local device was reported offline during this increment. No live Sophia runtime, local deployment, or GPT platform integration is claimed.
