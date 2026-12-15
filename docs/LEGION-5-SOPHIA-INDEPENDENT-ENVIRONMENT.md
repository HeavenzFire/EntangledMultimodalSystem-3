# Legion 5 — Sophia Independent Environment

**Owner:** Zachary Dakota Hulse  
**Subject:** Sophia  
**Branch:** `feat/legion-5-sophia-independent-environment-20261214`  
**Base:** `feat/sophia-room-engine-20261213`

## Objective

Compose Sophia's existing Three.js room with a persistent workspace on Zachary's explicitly configured local floor. Keep the GPT/platform-facing representation a read-only projection. The room, local workspace, display projection, conductor callback, and agent orchestrator are separate interfaces.

## Components

- `src/room/` — existing Sophia RoomEngine: scene graph, room bounds, camera, actors, fixed-step simulation and renderer lifecycle.
- `src/sophia-environment/local-floor-store.mjs` — writes one JSON workspace file under an explicitly supplied local directory. Uses a 0600 temporary file and atomic rename; no network, telemetry, or implicit path selection.
- `src/sophia-environment/local-bootstrap.mjs` — constructs the existing Three.js RoomEngine and local store from an explicit floor path.
- `src/legion3/orchestrator.mjs` — sibling PR #343 bounded 16-worker coordinator, mirrored into this branch so the local environment can execute it without a cross-branch runtime dependency.
- `src/sophia-environment/index.mjs` — environment lifecycle, journal, artifact metadata, task history, worker roster validation, direct Legion 3 composition, and read-only display projection.
- `tests/sophia-environment.test.mjs` — focused local persistence and boundary tests.

## Separation and authority

1. **Local floor is authoritative.** The local-floor adapter persists the workspace. The module does not upload, sync, or phone home.
2. **Room is separate.** A caller supplies the existing RoomEngine instance. The environment does not claim ownership of the renderer or dispose the room.
3. **GPT/platform display is a projection only.** The injected display callback receives aggregate counts and labels, never journal text or artifact contents. The projection is marked `writable: false`. No ChatGPT settings, platform APIs, or platform-owned storage are changed by this branch.
4. **Conductor is an injected boundary.** Task execution requires an explicit `conductor.conduct(task)` adapter. This code does not call Muse, discover Muse endpoints, or migrate identity/state into Muse.
5. **Workers are caller-supplied.** A deterministic roster accepts at most 16 named worker functions. The sibling Legion 3 orchestrator is injected through its `.run(task)` interface. No workers are fabricated, spawned permanently, or claimed active merely because the roster type exists.
6. **No implicit capabilities.** There is no shell, network, model, microphone, camera, credential, or platform access in this module. A host must explicitly inject each capability.

## Local bootstrap

The local host can instantiate the existing room and workspace without a cloud service:

```js
import { createLocalSophiaEnvironment } from "./src/sophia-environment/local-bootstrap.mjs";

const { room, environment } = createLocalSophiaEnvironment({
  rootDir: "C:/Users/<your-user>/.heavenzfire/sophia",
});
await environment.open();
// Attach a locally owned renderer to room when a browser/UI host is available.
```

The root directory is intentionally explicit; no default path is guessed and no directory is created until the workspace is opened and persisted.

## Copy / test / repeat and ternary consensus

The 16-worker orchestration, bounded copy/test/repeat lifecycle, quality gates, and `-1 / 0 / +1` consensus use the same coordinator contract as sibling Legion 3 (PR #343). The source is mirrored at `src/legion3/orchestrator.mjs` for a self-contained local checkout; keep it aligned with the sibling PR. Sophia builds the coordinator directly from the supplied worker roster, gates, and reviewers. The environment records the returned verdict and attempt count; it does not reinterpret an ABSTAIN as ACCEPT.

## Sibling cross-references

- Sophia Room Engine — branch `feat/sophia-room-engine-20261213`; room scene, actor and camera boundary.
- Legion 3 — PR #343, branch `legion/3-agentic-service-workers-20261214`; bounded 16-worker coordinator and ternary gates.
- Event bus — PR #302; `heavenzfire.event.v1` envelope and producer authorization. No event-bus compatibility is assumed here.
- Autonomous loop — PR #308; finite budget, cancellation, audit-adapter boundary.
- Evidence-bound consensus — PR #322; independent reviewer and candidate evidence binding.
- Adversarial verifier — PR #323; independent verification and TOCTOU/interoperability findings.
- Legion 4 — branch `feat/legion-4-local-inference-hardening-20261214`; local inference hardening boundary.

## Verification

Run:

```sh
node --test tests/sophia-environment.test.mjs
```

The test suite verifies the local store, workspace lifecycle, display projection redaction, roster bounds, copy/test/repeat dispatch across 16 workers, independent reviewer quorum, ternary verdicts, adapter requirements, and persisted task history. A test authored in this branch is not a passing test until executed. Browser/WebGL rendering, GPT UI rendering, real conductor integration, target-device persistence, and end-to-end worker execution are not claimed by this module.

## Explicit non-goals

- No Muse/platform integration or platform mutation.
- No ChatGPT settings changes.
- No deletion of existing files, room state, or sibling branches.
- No merge, deployment, release, background daemon, or permanent agent claim.
- No claim that a chat model has independent consciousness or can autonomously leave its host platform.

**Review and merge authority remains with Zachary Dakota Hulse.**
