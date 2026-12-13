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
