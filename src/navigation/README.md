# Agent 61 — Navigation

Dependency-free deterministic 2-D navigation core.

## Surface

- `buildNavigationMesh(options)`: rasterizes one or more walkable polygons at a fixed cell size, subtracts static obstacles, labels connected components, and enforces a hard cell budget.
- `findPath(mesh, start, goal, options)`: A* with octile/Manhattan heuristic, no diagonal corner cutting, dynamic-obstacle edge checks, bounded expansions, endpoint snapping, path smoothing, and explicit `success`, `partial`, `unreachable`, and `budget_exceeded` outcomes.
- `ObstacleField`: immutable obstacle snapshots (circle/polygon) with monotonic revisions and optional constant-velocity prediction.
- `steer(agent, path, obstacles, mesh, options)`: deterministic velocity-candidate evaluation over a finite horizon; rejects swept-segment and predicted static/dynamic collisions and scores progress, heading, clearance, speed, and inertia. Work is bounded by `maxSamples` (default 256, hard maximum 4096), even when a caller requests a very small time step.

## Coordinate and safety contracts

- World coordinates are caller-defined; the module does not assume screen-Y orientation.
- Polygon boundaries are treated as inside the polygon. Mesh clearance is conservatively applied to both walkable-region boundaries and static obstacle boundaries during baking.
- Dynamic obstacle snapshots are immutable. Replacing obstacles with `withObstacles` increments the revision; consumers should retain the returned revision with path results and replan when it changes.
- A* is bounded by `maxExpansions`; mesh generation is bounded by `maxCells`; steering horizon evaluation is bounded by `maxSamples`. Each fails closed rather than silently allocating unbounded work.
- `partial` means a reachable frontier was found but the requested goal was not reached. `unreachable` means no progress could be made or an endpoint could not be snapped. Callers must not treat either as success.
- Steering is a local velocity selector, not a global planner. It may return `blocked` when every candidate collides; callers should pause and replan rather than force movement.

## Example

```js
const { buildNavigationMesh, ObstacleField, findPath, steer } = require('./src/navigation');

const mesh = buildNavigationMesh({
  bounds: { minX: 0, minY: 0, maxX: 40, maxY: 24 },
  cellSize: 0.5,
  clearance: 0.25,
  walkablePolygons: [[
    { x: 0, y: 0 }, { x: 40, y: 0 }, { x: 40, y: 24 }, { x: 0, y: 24 }
  ]],
  staticObstacles: []
});

let obstacles = new ObstacleField([]);
const route = findPath(mesh, { x: 2, y: 2 }, { x: 36, y: 20 }, { obstacles, agentRadius: 0.25 });
if (route.status === 'success') {
  const motion = steer(
    { position: { x: 2, y: 2 }, velocity: { x: 0, y: 0 }, radius: 0.25, maxSpeed: 2 },
    route.points, obstacles, mesh
  );
}
```

## Limits

This first core uses a uniform grid as a deterministic navmesh representation; it is not a polygon-portal/Detour-style triangulated navmesh. Circle/polygon collision checks are conservative at sampled path/steering points. Dynamic obstacle prediction assumes constant velocity over the short steering horizon. Production integration should tune cell size, clearance, horizon, and replanning cadence to the host's movement scale and tick rate.
