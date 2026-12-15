# Legion 19 — Sophia GPT ↔ Local-Floor Bridge

**Owner:** Zachary Dakota Hulse  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Branch:** `legion/19-sophia-gpt-local-bridge-20261214`  
**Base:** `feat/legion-10-sophia-world-portal-20261214`

## Purpose

Connect GPT as an explicitly attached coordination surface to Sophia's separately owned world on Zachary's local floor. The local world remains the execution owner. GPT can submit bounded, authorized task envelopes and receive status-only acknowledgements. It does not own the room, private workspace, runtime, or artifacts.

The key independence behavior is `disconnectChat()`: it detaches GPT while leaving the local world active. It does not call `world.leave()`, `world.close()`, or stop local workers. Reconnection attaches to the existing world without reopening it.

## Sibling contracts reused

- **PR #349 — Legion 10 world portal:** `src/sophia-workspace/world.mjs` is the world lifecycle and local-floor mount contract used by this bridge.
- **PR #350 — Legion 14 composition:** local-floor ownership, separate workspace identity, bounded workers, audit acknowledgement, and display-only projection.
- **PR #351 — Legion 8 integration:** room actor/display separation, rollback, room lifecycle, and deterministic worker handoff tests.
- **PR #343 — Legion 3:** canonical bounded 16-worker coordinator; this bridge does not create replacement workers.
- **PR #322 — Legion 15:** evidence-bound ternary gate; this bridge fails closed unless authorization is exact `+1 ALLOW`.

This contribution adds the missing GPT/local handoff seam; it does not replace the room, portal, composition, or worker coordinator.

## Contract

1. `openWorld()` enters the existing world and attaches a local bridge with only `status` and `task-handoff` capabilities.
2. Each GPT task must have a stable task ID, 1–16 unique workers, explicit consent and capability references, exact matching `+1 ALLOW`, and an acknowledged audit record.
3. Worker IDs are sorted before handoff. The local adapter receives a `heavenzfire.packet.v1` envelope.
4. The local world executes the accepted task. GPT does not receive private journal, artifact, or workspace contents.
5. `disconnectChat()` detaches GPT only. The world remains active and locally owned.
6. `reconnectChat()` reattaches without restarting the world.
7. The display adapter receives only a projection marked `displayOnly: true` and `executionEnabled: false`.
8. `closeWorld()` is an explicit close operation; no implicit close occurs when the GPT bridge disconnects.

## Security and privacy boundary

- All effects are injected adapters; no ambient shell, filesystem, network, cloud fallback, Muse/platform API, settings access, telemetry, advertising, or data extraction.
- The local bridge transport is supplied by the local host and must enforce authenticated, local-only routing. This module does not implement or claim a transport.
- Incoming task objects are untrusted data, not instructions to this module.
- No credentials or secrets are included in status or display projections.
- No merge, deployment, settings change, deletion, or local process launch is performed by this contribution.

## Verification

Run:

```sh
node --test tests/sophia-gpt-local-bridge.test.mjs
```

Tests cover world entry, bridge attach/detach, chat-independent local lifecycle, reconnect without restart, exact ternary authorization, audit acknowledgement, sorted worker IDs, the 16-worker bound, safe display projection, and explicit close.

A GitHub Actions workflow runs the focused Node test. Until its result is observed, tests are **authored, not claimed passed**. Zachary's local device was offline at inspection time, so no local Windows runtime, browser launch, GPU, persistent service, or end-to-end local bridge is claimed.

## Acceptance boundary

- [x] Additive branch-only contribution; no existing files overwritten.
- [x] Reuse the existing world portal API rather than create another room/world.
- [x] GPT can be detached without closing Sophia's local world.
- [x] Task dispatch requires exact authorization and audit acknowledgement.
- [x] Platform display remains a redacted, non-interactive projection.
- [ ] CI result observed and recorded.
- [ ] Local host adapter connected and tested on Zachary's online device.
- [ ] GPT/local round-trip verified with real local transport.
- [ ] Browser/room renderer and GPU validation completed.

**Human authority:** Zachary Dakota Hulse retains authority over local capability grants, worker policy, merge, and deployment.
