# Agent 11 — Diegetic HUD

Six physical, in-room Three.js panels for Unified Field, Elysium Gateway, AEGIS,
PeerLink, Pantheon, and Archive.

## Contract

- Panels are world-space meshes, not DOM overlays.
- `HudController` is independent of Three.js and can be tested in Node/Jest.
- A panel starts as `UNKNOWN`. It becomes `ONLINE` or `OFFLINE` only when an
  explicit producer submits `online: true|false`; missing telemetry is never
  presented as healthy.
- Telemetry older than the configured freshness window is displayed as `STALE`.
- Payload text is control-character sanitized and bounded; metric rows are capped at five.
- The HUD is display-only. It does not create network connections, read credentials,
  record webcam data, or claim that a subsystem is connected.

## Integration

```js
const { HudController } = require('./hud/hud-controller');
const { DiegeticHud } = require('./hud/diegetic-hud');

const hudState = new HudController({ staleAfterMs: 15_000 });
const hud = new DiegeticHud(THREE, scene, hudState);

// Call from trusted, already-authorized subsystem health adapters:
hudState.update('peerlink', {
  online: peerHealth.ok,
  headline: peerHealth.summary,
  metrics: [
    { label: 'PEERS', value: peerHealth.peersOnline },
    { label: 'QUEUED', value: peerHealth.queuedTasks }
  ],
  source: 'peerlink-health-adapter'
});

// Call from the room's render loop so panels visibly age into STALE without new telemetry.
hud.refresh();

// On room teardown:
hud.dispose();
```

Use the exact panel IDs: `unified-field`, `elysium-gateway`, `aegis`,
`peerlink`, `pantheon`, `archive`.

## Verification

From repository root:

```bash
npm test -- --runInBand tests/hud-controller.test.js
```

The tests cover six-panel registration, honest UNKNOWN defaults, telemetry updates,
revision notifications, stale-data detection, input validation, text bounds, and reset.
The browser renderer additionally requires a DOM canvas and a Three.js scene; it should
be smoke-tested in the full room runtime.


## Hardened event projection

The controller strips Unicode control/format characters (including bidi controls), freezes metric records, rejects invalid clocks/timestamps, marks future-dated telemetry STALE, and isolates subscriber exceptions. Inspect bounded failures with `getNotificationFailures()`.

The optional `event-projection.mjs` adapter subscribes to an already-validated event bus. The host must register `hud.panel.updated` with its `EventContractRegistry` and authorize its producer before attaching:

```js
import { attachHudEventProjection } from './event-projection.mjs';
const detach = attachHudEventProjection({ bus, controller: hudState });
// teardown: detach();
```

The adapter does not register contracts, authenticate producers, create connections, or establish health. It projects only validated events into canonical panel IDs.

## Native Node verification

Run with Node.js 22+:

```bash
node --test tests/hud-controller.node.test.mjs tests/hud-event-projection.test.mjs tests/diegetic-hud.test.mjs
```

The renderer tests use fake Three.js/canvas objects. They verify lifecycle and resource disposal but do not replace real-browser visual inspection. See `docs/instance-13-hud.md` and `evidence/heavenzfire-packet-v1-instance-13-hud.json`.
