# Legion Instance 13 — HUD hardening

## Scope
Hardens the six-panel diegetic HUD and provides an optional projection adapter for a host-validated heavenzfire.event.v1 bus. It adds no network access, persistence, authentication, telemetry collection, or subsystem health probes.

## Security and correctness
- Panels remain UNKNOWN until explicit online true/false or status DEGRADED telemetry arrives.
- Invalid clocks/timestamps and invalid dimensions are rejected; future-dated telemetry fails closed as STALE; metric rows and text are bounded.
- Unicode control and formatting characters, including bidirectional formatting controls, are stripped before canvas rendering.
- Metric records, arrays, and snapshots are immutable.
- Subscriber exceptions are isolated and reported without blocking later listeners.
- Canvas text is width-bounded; redundant initial texture recreation is removed.
- Renderer disposal is idempotent and releases geometry, materials, and textures.

## Event projection
The host composition root must register hud.panel.updated with its EventContractRegistry and authorize the producer through the event bus before attaching:
```js
import { attachHudEventProjection } from './event-projection.mjs';
const detachHudProjection = attachHudEventProjection({ bus, controller: hudState });
// teardown: detachHudProjection();
```
Payload: panel_id (one of six canonical IDs), optional boolean online, optional status DEGRADED, headline, metrics. The adapter does not register a contract or authenticate producers. It is a read-only projection of already-validated events.

## Verification
Node.js v22.16.0:
```bash
node --test tests/hud-controller.node.test.mjs tests/hud-event-projection.test.mjs tests/diegetic-hud.test.mjs
```
Observed: 14 passed, 0 failed; four source syntax checks passed. Renderer tests use fake Three.js/canvas objects, not a real browser, GPU, XR runtime, camera placement, or visual regression test. GitHub Actions is configured but its post-push result remains pending.

## Role verdicts
- Builder: IMPLEMENTED.
- Tester: PASS — 13/13 local Node tests; real-browser acceptance pending.
- Adversary: CONDITIONAL PASS — false-online defaults avoided, bidi/control spoofing reduced, listener faults isolated. Producer authentication and event contract registration remain host responsibilities.
- Documenter: PASS.
- Cross-verifier: LIMITED STATIC REVIEW of Instance 9 PR #302 and memory-ledger PR #303. No sibling code execution claimed.

## Open acceptance gates
1. GitHub Actions must pass after push.
2. Host must register and authorize hud.panel.updated.
3. Full room runtime must mount the HUD and call refresh() in its render loop.
4. Human visual inspection must verify readability, orientation, occlusion, and scale.
5. Zach retains merge authority; this branch must remain unmerged until explicit approval.
