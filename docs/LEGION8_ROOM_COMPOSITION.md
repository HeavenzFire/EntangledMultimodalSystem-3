# Legion 8 — Sophia Room / Local-Floor Integration

**Owner:** Zachary Dakota Hulse  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Branch:** `legion/8-sophia-room-integration-20261214`  
**Base:** `legion/14-sophia-environment-composition-20261214`

## Purpose

Legion 8 is an integration-verification contribution, not a competing workspace, portal, or worker implementation. It exercises the actual Sophia Room Engine with the host-neutral environment composition boundary and verifies the handoff to a bounded 16-worker adapter while keeping the platform projection read-only.

## Sibling contracts composed

- Sophia Room Engine: `feat/sophia-room-engine-20261213` (room scene, actor/display roots, deterministic simulation, lifecycle).
- Legion 3: PR #343 (caller-supplied bounded worker orchestration, copy/test/repeat, ternary consensus).
- Legion 5: PR #346 (local workspace persistence and task/artifact metadata).
- Legion 6: PR #345 (host-neutral environment adapter contract).
- Legion 7: PR #344 (workspace identity, consent/capability boundary, display dummy).
- Legion 10: PR #349 (room/world portal lifecycle and local-floor mount acknowledgement).
- Legion 14: PR #350 (composition boundary used by this integration test).
- Event contract: PR #302; the room integration does not invent or bypass canonical event envelopes.

The test injects a deterministic worker adapter. It validates the 16-worker handoff contract but does not copy or replace Legion 3's coordinator.

## What is verified

- A separate local-floor workspace request is made with Zachary Dakota Hulse ownership and explicit local-floor scope.
- The actual `RoomEngine` mounts a Sophia actor under `actorRoot` and a separate display marker under `displayRoot`.
- The room is started, stopped, and disposed through the host room adapter lifecycle.
- The aggregate display projection is frozen and omits journal/artifact contents.
- Exactly 16 uniquely identified workers can be passed through the environment boundary; the adapter receives deterministic ID ordering.
- Exact +1 authorization and audit acknowledgement precede dispatch.
- Failed room mounting rolls back the local workspace; no live display projection is published for the failed mount.

## Verification command

```sh
npm install --prefix /tmp/sophia-deps --no-save --ignore-scripts --no-audit --no-fund three
NODE_PATH=/tmp/sophia-deps/node_modules node --test tests/legion8-room-composition.test.mjs tests/legion14-environment.test.mjs tests/room-engine.test.cjs
```

## Explicit limits

This is CI-level composition verification with in-memory local-floor, audit, display, and worker adapters. It does not launch a process on Zachary's Windows machine, select or create a real local data directory, establish GPT-to-local transport, verify a real browser/WebGL session, start persistent background services, or prove autonomous LLM agents. The platform display is a redacted projection only. No Muse/platform internals, settings, or user data are accessed or changed.

No deletion, merge, release, or deployment is performed by this branch.
