# Legion 14 — Sophia Environment Composition

**Attribution:** Zachary Dakota Hulse  
**Branch:** `legion/14-sophia-environment-composition-20261214`

## Purpose

Provide a host-neutral composition boundary for Sophia's separate room and workspace. GPT is a conversational entrance, not the owner of the workspace. Zachary's explicitly configured local floor is the authoritative storage/execution boundary. A platform-facing view is a redacted, display-only projection.

This contribution deliberately composes sibling work instead of cloning it:

- Sophia Room Engine branch: `feat/sophia-room-engine-20261213`
- Legion 3 bounded 16-worker coordinator: PR #343
- Legion 5 independent workspace/persistence: PR #346
- Legion 6 environment contract: PR #345
- Legion 7 workspace lifecycle/capability boundary: PR #344
- Legion 15 evidence-bound consensus: PR #322
- Legion 5 autonomous loop: PR #308

These sibling branches and PRs remain independent contributions until reviewed and integrated. This module does not claim their code is present in this branch.

## Composition contract

`createSophiaEnvironment` requires injected adapters:

- `localFloor.openWorkspace`: must persist to an explicitly selected local-floor location and must not redirect to Muse, a platform store, or cloud.
- `room.mount/unmount`: owns room rendering and lifecycle.
- `orchestrator.dispatch`: delegates to the separately implemented bounded worker coordinator.
- `authorize`: returns a ternary decision bound to the exact consent and capability references.
- `audit.acknowledge`: confirms durable audit acceptance before dispatch.
- `display.publish`: receives aggregate status/counts only; no journal, artifact, task, or prompt contents.

Only exact `+1 ALLOW` with matching references and audit acknowledgement can dispatch. `-1 DENY`, `0 ABSTAIN`, malformed or mismatched decisions fail closed. Worker rosters are caller-supplied, uniquely identified, deterministic, and capped at 16.

## Boundaries

- No implicit worker creation, background daemon, shell, arbitrary filesystem, network, cloud fallback, telemetry, camera, microphone, credentials, or model-provider calls.
- No GPT settings mutation.
- No Muse/platform internals or platform write authority; the display adapter is projection-only.
- No delete, merge, deployment, or automatic settings changes.
- Local-floor path selection, encryption, durable persistence, process supervision, and OS permissions remain the responsibility of the concrete local adapter and host.
- This module does not launch a local application from inside a chat.

## Verify

Run with Node.js 22 or newer:

```bash
node --test tests/legion14-environment.test.mjs
node --check src/sophia/legion14-environment.mjs
```

The tests exercise the injected contract with in-memory fakes. They do not verify a real Windows local-floor adapter, room renderer, GPT display integration, actual worker execution, durable storage, or end-to-end operation.

## Status

**GitHub Actions verification:** Node.js 22 syntax check passed and all 10 focused tests passed (0 failures) in [run 49440014720](https://github.com/HeavenzFire/EntangledMultimodalSystem-3/actions/runs/49440014720). This is contract-level CI evidence only. A real Windows local-floor adapter, room renderer, GPT display integration, actual worker execution, durable storage, and end-to-end operation remain unverified.
