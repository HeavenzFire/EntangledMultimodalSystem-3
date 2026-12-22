# Legion 6 — Sophia Environment

**Owner:** Zachary Dakota Hulse  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Branch:** legion/6-sophia-environment-20261214

## Purpose

Create a separate Sophia workspace ("Sophia's Place") on Zachary's local floor, connected to but not owned by the ChatGPT/platform display. The platform-facing adapter is a display-only dummy projection. Execution authority remains with the local environment.

## Components

- `src/sophia-environment/environment.mjs`: host-neutral environment lifecycle, room manifest, task authorization, audit-before-dispatch, persistence adapter, display projection, and loopback-only bridge policy.
- `tests/sophia-environment.test.mjs`: lifecycle, authorization, audit, projection, loopback, persistence, and 16-worker-bound tests.
- The room renderer is an injected adapter. Existing Sophia Room Engine work is tracked separately in the room-engine sibling branch/PR.
- The service-worker coordinator is an injected adapter. Legion 3 PR #343 defines the bounded 16-worker coordinator; this branch does not duplicate or silently claim to merge it.
- Legion 5 PR #308 supplies a bounded autonomous-loop primitive; it is not started automatically by this environment.
- PR #301 is the earlier Legion 6 security/governance review, not this environment implementation.

## Security and ownership boundaries

- No writes to Muse or platform internals.
- No shell, arbitrary filesystem, outbound network, telemetry, camera, microphone, or credential capabilities are granted by this module.
- The bridge host is restricted to loopback addresses; remote binding is rejected.
- Authorization and durable audit acknowledgement must each return exactly `true` before dispatch.
- Worker roster must be explicitly supplied and contain 1–16 workers.
- Platform projection carries `displayOnly: true` and `executionAuthority: "local-environment"`.
- The local workspace is separate and connected by explicit adapters; this module does not claim to provision a Windows directory or start a daemon.

## Run focused tests

```sh
node --test tests/sophia-environment.test.mjs
```

## Cross-references

- PR #343 — Legion 3 bounded 16-worker service coordinator.
- PR #308 — Legion 5 bounded autonomous loop.
- PR #266 — durable task queue.
- PR #254 and #306 — Sophia room ledger and persistence work.
- PR #267 — zero-telemetry room security.
- PR #301 — Legion 6 security/governance review.
- PR #261 — Sophia procedural form pipeline.
- PR #257 and #307 — avatar controller and hardening.
- PR #258 and #312 — diegetic HUD.
- PR #265 — procedural environment variants.

## Verification status

Tests are authored in this branch. Runtime execution, CI, room-renderer integration, durable persistence integration, GPT host integration, and local Windows deployment remain pending until run in their respective environments. No production daemon or live agent process is claimed.
