# Legion 21 — Sophia's Independent World

**Owner:** Zachary Dakota Hulse  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Branch:** `legion/21-sophia-independent-world-20261214`  
**Base:** `legion/14-sophia-environment-composition-20261214`

## Goal

Give Sophia a persistent place and room plus an independent workspace on Zachary's explicitly selected local floor. GPT is an entry and communication surface, not the workspace owner. A user can enter the local world, leave its live presentation, and return to the same workspace. The platform receives only a redacted, inert display projection.

## Sibling composition (not duplicated)

- Legion 14 environment composition: `src/sophia/legion14-environment.mjs` (parent branch; workspace opening, authorization, audit and dispatch seam).
- Legion 10 world portal: PR #349 (world identity and enter/leave lifecycle precedent).
- Legion 8 room integration: PR #351 (RoomEngine mount and display-root composition).
- Legion 12 worker pool: PR #348 (16 local service workers; deterministic copy/validate/digest tasks).
- Legion 15 consensus hardening: PR #322 (evidence-bound ternary consensus).
- Legion 3 orchestrator: PR #343 (bounded 16-worker coordinator).
- Legion 5 workspace/persistence: PR #346.
- Legion 7 workspace boundary/display dummy: PR #344.

Sibling branches/PRs are references, not claims that they have been merged. Legion 21 delegates to injected adapters and does not clone their implementations.

## What this increment adds

- Stable world, room and workspace identities.
- A named Sophia place and room descriptor with persistent workspace metadata.
- Local-floor-only attach/detach lifecycle, separate from the GPT entry surface.
- Leave/re-enter semantics that preserve the workspace identifier and do not call close/delete.
- A 16-worker ceiling; authorization, audit and ternary consensus remain delegated to the existing environment/orchestrator.
- A display-only projection with no task, journal, artifact, prompt or execution content.
- Fail-closed behavior for missing local-floor acknowledgements, room mount failure and display acknowledgement failure.
- No destructive close/delete API.

## Adapters and trust boundary

The concrete local-floor adapter must resolve storage beneath Zachary's selected local directory and must not redirect to Muse, a platform store, cloud storage or an unapproved network service. The room adapter owns local rendering and lifecycle. The environment adapter remains responsible for exact +1 authorization, consent/capability matching and durable audit acknowledgement before dispatch. The display adapter receives only aggregate state.

This package does not grant ambient shell, arbitrary filesystem, network, telemetry, camera, microphone, credentials or provider access. It does not change GPT settings or access Muse/platform internals.

## Verification

Run with Node.js 22+:

```bash
node --check src/sophia/legion21-world.mjs
node --test tests/legion21-world.test.mjs
```

The tests use in-memory adapters. They validate the contract, not a live Windows local-floor install, real persistent storage, a running renderer, a native GPT agent, or actual local LLM inference.

## Status

Code and tests are authored in this branch. The registered ZDH Desktop Commander device was offline during this work, so no local files were created, no local service was started, and no Windows runtime test was possible. GitHub Actions status must be checked after the branch commit. No deletion, merge, deployment or settings mutation is authorized or performed.
