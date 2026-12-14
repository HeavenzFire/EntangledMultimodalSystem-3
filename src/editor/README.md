# Agent 49 — Room Editor Core

A dependency-free, deterministic room-layout editing core for browser or Node hosts. The host renders the returned gizmo descriptor and forwards pointer/keyboard transforms; this package owns document integrity and edit semantics.

## Capabilities

- Room-local X/Z floor plan with Y elevation, oriented rectangular footprints, dimensions, per-item properties and navigation metadata.
- Translate/rotate/scale gizmo contract (`gizmo()`); grid snapping for X/Z, optional vertical and angular increments; multi-selection translation, rotation and scale.
- Bounded undo/redo history with snapshot rollback on failed mutations; one history entry per multi-object operation.
- Oriented-box collision detection using the separating-axis theorem, room-polygon containment, vertical separation, and independent navigation-clearance rules.
- Versioned JSON import/export, deterministic item ordering, duplicate-ID/schema checks, and atomic import (optional reject-invalid mode).
- No network calls, telemetry, filesystem access, or implicit persistence.

## Minimal integration

```js
const { RoomEditor } = require('./src/editor/room-editor');
const editor = new RoomEditor({ gridSize: 0.25 });
editor.add({
  id: 'table-01', type: 'furniture',
  position: { x: 1, y: 0, z: 2 },
  size: { width: 1.6, depth: 0.8, height: 0.75 },
  rotation: 0,
  nav: { blocks: true, clearance: 1.0 }
});
const gizmo = editor.gizmo('table-01'); // host renders translate/rotate/scale handles
editor.transform('table-01', { position: { x: 1.24, z: 2.1 } });
const validation = editor.validate();
const layoutJson = editor.export();
```

`transform()` snaps by default; pass `{ snap: false }` for precision overrides. `setGrid({ enabled, size, origin, vertical, rotation })` configures snapping (vertical and rotation are optional increments; zero disables them). The default room is a 20×20 square centered at the origin. `room.boundary` is a simple polygon in world X/Z coordinates. Navigation clearance is metadata supplied by the host's navmesh/portal model; this core checks declared clearance and does not claim to generate or bake a navmesh.

## Validation semantics

- `COLLISION`: two oriented rectangular footprints overlap in X/Z and their Y intervals overlap.
- `OUT_OF_BOUNDS`: a footprint corner lies outside the room polygon or a footprint edge crosses a concave boundary.
- `NAV_CLEARANCE`: a blocking item declares less clearance than `room.nav.minClearance`.

Touching edges are not collisions. Polygon boundaries count as inside. Validation is deterministic and returns structured issue codes suitable for UI highlighting and CI assertions.

## Tests

Run from repository root with Jest: `npx jest tests/editor/room-editor.test.js --runInBand`.
