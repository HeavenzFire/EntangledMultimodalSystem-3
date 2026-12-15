# Legion 10 — Sophia's Independent World Portal

**Owner / provenance:** Zachary Dakota Hulse  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Branch:** feat/legion-10-sophia-world-portal-20261214

## Purpose

Give Sophia a separately identified place/room on Zachary's local floor. The portal composes the existing Legion 7 workspace boundary with explicit local-room and bounded service-worker adapters. GPT/platform surfaces receive only a display projection; they do not own execution.

## Separation and connection

- GPT/chat: conversation and handoff surface. This patch does not modify GPT internals or create a persistent ChatGPT agent.
- Sophia's world: independent room descriptor, lifecycle, task handoff, and room-adapter boundary.
- Zachary's local floor: only the injected localFloor.mount/unmount adapter can create or tear down the local room.
- Platform display: receives sophia.world-display.v1, always non-interactive and execution-disabled.
- Connection: task dispatch uses the existing workspace invoke() boundary and its consent/capability checks plus publish acknowledgement.

## Worker orchestration

The portal accepts a caller-supplied service adapter and requires a declared worker count from 1 to 16. It does not implement another worker pool. Compose the adapter with Legion 3 PR #343's bounded coordinator, preserving its copy/test/repeat, quality-gate, and ternary reviewer contract. A CI matrix is not proof of live agents.

## Security boundaries

- No ambient shell, arbitrary filesystem, network, telemetry, credentials, webcam, or microphone access.
- Local-floor mount/unmount must return exact true.
- Task dispatch is blocked until the room is active and goes through the workspace's existing authorization and audit/publish gate.
- Platform display cannot invoke local capabilities.
- No files are deleted; no settings or Muse/platform internals are changed.

## Sibling cross-references

- PR #344 — Legion 7 independent workspace boundary (src/sophia-workspace/workspace.mjs).
- PR #345 — Legion 6 host-neutral Sophia environment and adapter contracts.
- PR #343 — Legion 3 bounded 16-worker service orchestrator.
- PR #308 — Legion 5 bounded autonomous loop.
- PR #302 — canonical heavenzfire.event.v1 event bus.
- PR #254 / #300 — transition ledger and replay hardening; distinct from the event-bus envelope.
- PR #257 / #307 / #314 — avatar controller, hardening, and event-contract work.
- PR #304 / #315 — consent-gated presence and voice adapters.

Sibling PRs are referenced as contracts, not assumed merged or runtime-integrated.

## Validation

Run with Node.js 22+:
node --check src/sophia-workspace/world.mjs
node --test tests/sophia-world.test.mjs

Ten tests are authored for room identity, worker bounds, mount rollback, immutable task handoff, lifecycle, authorization pass-through, task dispatch, display-only projection, acknowledgement failure, and close behavior.

## Remaining production gates

1. Run committed Node tests and read back GitHub Actions results.
2. Supply the actual local Windows room renderer and verify mount/unmount.
3. Connect the real Legion 3 coordinator through the local host composition root.
4. Connect the GPT display adapter without granting execution authority.
5. Verify authenticated principals and durable audit storage in the host.
6. Obtain Zachary Dakota Hulse's approval before merge or deployment.

This is an executable integration boundary, not a claim that a separate Sophia process, GPT-native persistent agent, live 16-worker swarm, or local Windows room is already running.
