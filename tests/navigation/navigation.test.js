'use strict';

const {
  ObstacleField, buildNavigationMesh, findPath, steer, geometry
} = require('../../src/navigation');

const room = () => buildNavigationMesh({
  bounds: { minX: 0, minY: 0, maxX: 20, maxY: 12 },
  cellSize: 1,
  walkablePolygons: [[
    { x: 0, y: 0 }, { x: 20, y: 0 }, { x: 20, y: 12 }, { x: 0, y: 12 }
  ]],
  staticObstacles: [{
    type: 'polygon',
    polygon: [{ x: 8, y: 0 }, { x: 12, y: 0 }, { x: 12, y: 8 }, { x: 8, y: 8 }]
  }]
});

describe('Agent 61 navigation core', () => {
  test('generates bounded mesh, classifies components and rejects invalid budgets', () => {
    const mesh = room();
    expect(mesh.buildStats.totalCells).toBe(240);
    expect(mesh.buildStats.walkableCells).toBeLessThan(240);
    expect(mesh.componentCount).toBe(1);
    expect(() => buildNavigationMesh({
      bounds: { minX: 0, minY: 0, maxX: 100, maxY: 100 },
      cellSize: 0.01, walkablePolygons: [[{x:0,y:0},{x:100,y:0},{x:100,y:100}]],
      maxCells: 100
    })).toThrow(/maxCells/);
  });

  test('bakes agent clearance into walkable polygon boundaries', () => {
    const mesh = buildNavigationMesh({
      bounds: { minX: 0, minY: 0, maxX: 4, maxY: 4 }, cellSize: 1, clearance: 0.75,
      walkablePolygons: [[{x:0,y:0},{x:4,y:0},{x:4,y:4},{x:0,y:4}]]
    });
    expect(mesh.isStaticWalkable(mesh.worldToCell({x:0.5,y:1.5}))).toBe(false);
    expect(mesh.isStaticWalkable(mesh.worldToCell({x:1.5,y:1.5}))).toBe(true);
  });

  test('A* routes around static geometry and smoothing preserves traversability', () => {
    const mesh = room();
    const result = findPath(mesh, { x: 2.5, y: 2.5 }, { x: 17.5, y: 2.5 });
    expect(result.status).toBe('success');
    expect(result.expanded).toBeGreaterThan(0);
    expect(result.points.length).toBeGreaterThanOrEqual(2);
    expect(result.rawPoints.length).toBeGreaterThan(result.points.length);
  });

  test('prevents diagonal corner cutting', () => {
    const mesh = buildNavigationMesh({
      bounds: { minX: 0, minY: 0, maxX: 3, maxY: 3 }, cellSize: 1,
      walkablePolygons: [[{x:0,y:0},{x:3,y:0},{x:3,y:3},{x:0,y:3}]],
      staticObstacles: [
        { type: 'circle', center: {x:1.5,y:0.5}, radius: 0.6 },
        { type: 'circle', center: {x:0.5,y:1.5}, radius: 0.6 }
      ]
    });
    const neighbors = mesh.neighbors(0, true);
    expect(neighbors.some(n => n.index === 4)).toBe(false);
  });

  test('dynamic obstacle snapshots are immutable and invalidate path metadata by revision', () => {
    const mesh = room();
    const empty = new ObstacleField();
    const occupied = empty.withObstacles([{ id: 'moving-crate', type: 'circle', center: {x: 10,y: 2}, radius: 2 }]);
    expect(empty.revision).toBe(0);
    expect(occupied.revision).toBe(1);
    expect(empty.obstacles).toHaveLength(0);
    const route = findPath(mesh, {x:2.5,y:2.5}, {x:17.5,y:2.5}, {obstacles: occupied});
    expect(route.obstacleRevision).toBe(1);
    expect(route.status).toBe('success');
  });

  test('bounds steering samples even when callers request an extremely small timestep', () => {
    const agent = { position: {x:0,y:0}, velocity: {x:0,y:0}, radius:0.1, maxSpeed:1 };
    const field = new ObstacleField();
    const result = steer(agent, [{x:5,y:0}], field, undefined, {
      horizon: 1, timeStep: 1e-12, maxSamples: 4
    });
    expect(result.status).toBe('steering');
    expect(() => steer(agent, [{x:5,y:0}], field, undefined, {
      horizon: 1, timeStep: 0.1, maxSamples: 5000
    })).toThrow(/maxSamples/);
  });

  test('treats collinear and boundary-touching segments as intersections', () => {
    expect(geometry.segmentsIntersect(
      { x: 0, y: 0 }, { x: 2, y: 0 }, { x: 1, y: 0 }, { x: 3, y: 0 }
    )).toBe(true);
    const field = new ObstacleField([{
      type: 'polygon',
      polygon: [{x:1,y:1},{x:2,y:1},{x:2,y:2},{x:1,y:2}]
    }]);
    expect(field.blocksSegment({x:0,y:1},{x:3,y:1})).toBe(true);
  });

  test('freezes nested obstacle geometry and navmesh coordinate state', () => {
    const field = new ObstacleField([{ type: 'circle', center: { x: 2, y: 3 }, radius: 1 }]);
    const mesh = room();
    expect(() => { field.obstacles[0].center.x = 99; }).toThrow();
    expect(() => { mesh.origin.x = 99; }).toThrow();
    expect(() => { mesh.walkable[0] = 0; }).toThrow();
  });

  test('reports disconnected or blocked goals with a useful partial/unreachable status', () => {
    const mesh = buildNavigationMesh({
      bounds: { minX: 0, minY: 0, maxX: 10, maxY: 5 }, cellSize: 1,
      walkablePolygons: [[{x:0,y:0},{x:10,y:0},{x:10,y:5},{x:0,y:5}]],
      staticObstacles: [{ type: 'polygon', polygon: [{x:4,y:0},{x:6,y:0},{x:6,y:5},{x:4,y:5}] }]
    });
    const result = findPath(mesh, {x:1.5,y:2.5}, {x:8.5,y:2.5});
    expect(['partial', 'unreachable']).toContain(result.status);
    expect(result.reason).toBe('goal-not-reachable-from-start');
  });

  test('handles out-of-bounds targets and bounded A* expansion explicitly', () => {
    const mesh = room();
    const outside = findPath(mesh, {x:2,y:2}, {x:100,y:100}, {maxSnapDistance: 1});
    expect(outside.status).toBe('unreachable');
    expect(outside.reason).toBe('goal-outside-or-blocked');
    const limited = findPath(mesh, {x:1.5,y:1.5}, {x:18.5,y:10.5}, {maxExpansions: 1});
    expect(limited.status).toBe('budget_exceeded');
    expect(limited.expanded).toBe(1);
  });

  test('steering chooses a safe velocity or an explicit blocked/no-path result', () => {
    const mesh = room();
    const field = new ObstacleField([{type:'circle', center:{x:5,y:5}, radius:1, velocity:{x:0,y:0}}]);
    const result = steer({
      position: {x:2,y:5}, velocity: {x:0,y:0}, radius:0.25, maxSpeed:1
    }, [{x:10,y:5}], field, mesh);
    expect(['steering', 'blocked']).toContain(result.status);
    expect(Number.isFinite(result.velocity.x)).toBe(true);
    expect(steer({position:{x:0,y:0}}, [], field, mesh).status).toBe('no-path');
  });

  test('steering checks swept segments so coarse time steps cannot tunnel through thin obstacles', () => {
    const field = new ObstacleField([{ type: 'circle', center: { x: 0.5, y: 0 }, radius: 0.1 }]);
    const result = steer({
      position: { x: 0, y: 0 }, velocity: { x: 0, y: 0 }, radius: 0.1, maxSpeed: 1
    }, [{ x: 5, y: 0 }], field, undefined, { horizon: 1, timeStep: 1 });
    expect(result.status).toBe('steering');
    expect(Math.abs(result.velocity.y)).toBeGreaterThan(0.01);
  });

  test('rejects malformed polygons and non-finite coordinates', () => {
    expect(() => buildNavigationMesh({
      bounds:{minX:0,minY:0,maxX:5,maxY:5},cellSize:1,
      walkablePolygons:[[{x:0,y:0},{x:1,y:1}]]
    })).toThrow(/at least 3/);
    expect(() => findPath(room(), {x:NaN,y:1}, {x:2,y:2})).toThrow(/finite/);
  });
});
