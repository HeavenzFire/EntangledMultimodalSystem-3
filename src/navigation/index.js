'use strict';

/**
 * Deterministic 2-D navigation primitives.
 *
 * Coordinate convention: world X grows right, world Y grows down or up
 * consistently with the caller. No renderer, clock, network, or global state
 * is consulted by this module.
 */

const EPSILON = 1e-9;
const SQRT2 = Math.SQRT2;

function finiteNumber(value, name) {
  if (!Number.isFinite(value)) throw new TypeError(name + ' must be finite');
  return value;
}

function positiveNumber(value, name, allowZero = false) {
  finiteNumber(value, name);
  if (allowZero ? value < 0 : value <= 0) {
    throw new RangeError(name + (allowZero ? ' must be >= 0' : ' must be > 0'));
  }
  return value;
}

function point(value, name = 'point') {
  if (!value || typeof value !== 'object') throw new TypeError(name + ' must be {x,y}');
  return { x: finiteNumber(value.x, name + '.x'), y: finiteNumber(value.y, name + '.y') };
}

function distanceSquared(a, b) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return dx * dx + dy * dy;
}

function distance(a, b) {
  return Math.sqrt(distanceSquared(a, b));
}

function dot(a, b) {
  return a.x * b.x + a.y * b.y;
}

function normalize(v) {
  const length = Math.hypot(v.x, v.y);
  return length <= EPSILON ? { x: 0, y: 0 } : { x: v.x / length, y: v.y / length };
}

function closestPointOnSegment(p, a, b) {
  const ab = { x: b.x - a.x, y: b.y - a.y };
  const denom = dot(ab, ab);
  const t = denom <= EPSILON ? 0 : Math.max(0, Math.min(1, dot({ x: p.x - a.x, y: p.y - a.y }, ab) / denom));
  return { x: a.x + ab.x * t, y: a.y + ab.y * t };
}

function pointInPolygon(p, polygon) {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const a = polygon[j];
    const b = polygon[i];
    const nearest = closestPointOnSegment(p, a, b);
    if (distanceSquared(p, nearest) <= EPSILON * EPSILON) return true;
    const crosses = ((a.y > p.y) !== (b.y > p.y)) &&
      (p.x < ((b.x - a.x) * (p.y - a.y)) / (b.y - a.y) + a.x);
    if (crosses) inside = !inside;
  }
  return inside;
}

function pointSegmentDistance(p, a, b) {
  return distance(p, closestPointOnSegment(p, a, b));
}

function polygonBoundaryDistance(p, polygon) {
  let minimum = Infinity;
  for (let i = 0; i < polygon.length; i++) {
    minimum = Math.min(minimum, pointSegmentDistance(p, polygon[i], polygon[(i + 1) % polygon.length]));
  }
  return minimum;
}

function validatePolygon(poly, name) {
  if (!Array.isArray(poly) || poly.length < 3) throw new TypeError(name + ' must contain at least 3 points');
  const result = poly.map((p, i) => point(p, name + '[' + i + ']'));
  let twiceArea = 0;
  for (let i = 0; i < result.length; i++) {
    const a = result[i];
    const b = result[(i + 1) % result.length];
    twiceArea += a.x * b.y - b.x * a.y;
  }
  if (Math.abs(twiceArea) <= EPSILON) throw new RangeError(name + ' must have non-zero area');
  return result;
}

function normalizeObstacle(raw, index) {
  if (!raw || typeof raw !== 'object') throw new TypeError('obstacle[' + index + '] must be an object');
  const id = raw.id === undefined ? 'obstacle-' + index : String(raw.id);
  if (raw.type === 'circle' || raw.radius !== undefined) {
    const center = point(raw.center, 'obstacle[' + index + '].center');
    const radius = positiveNumber(raw.radius, 'obstacle[' + index + '].radius', true);
    const velocity = raw.velocity ? point(raw.velocity, 'obstacle[' + index + '].velocity') : { x: 0, y: 0 };
    return Object.freeze({ id, type: 'circle', center: Object.freeze(center), radius, velocity: Object.freeze(velocity) });
  }
  const polygon = validatePolygon(raw.polygon, 'obstacle[' + index + '].polygon');
  const velocity = raw.velocity ? point(raw.velocity, 'obstacle[' + index + '].velocity') : { x: 0, y: 0 };
  const frozenPolygon = Object.freeze(polygon.map(p => Object.freeze(p)));
  return Object.freeze({ id, type: 'polygon', polygon: frozenPolygon, velocity: Object.freeze(velocity) });
}

function pointBlockedByObstacle(p, obstacle, radius = 0) {
  if (obstacle.type === 'circle') {
    const combined = obstacle.radius + radius;
    return distanceSquared(p, obstacle.center) <= combined * combined;
  }
  if (pointInPolygon(p, obstacle.polygon)) return true;
  if (radius <= 0) return false;
  for (let i = 0; i < obstacle.polygon.length; i++) {
    if (pointSegmentDistance(p, obstacle.polygon[i], obstacle.polygon[(i + 1) % obstacle.polygon.length]) <= radius) return true;
  }
  return false;
}

function segmentBlockedByObstacle(a, b, obstacle, radius = 0) {
  if (obstacle.type === 'circle') {
    const nearest = closestPointOnSegment(obstacle.center, a, b);
    const combined = obstacle.radius + radius;
    return distanceSquared(nearest, obstacle.center) <= combined * combined;
  }
  if (pointBlockedByObstacle(a, obstacle, radius) || pointBlockedByObstacle(b, obstacle, radius)) return true;
  for (let i = 0; i < obstacle.polygon.length; i++) {
    const c = obstacle.polygon[i];
    const d = obstacle.polygon[(i + 1) % obstacle.polygon.length];
    if (segmentsIntersect(a, b, c, d)) return true;
    if (radius > 0 && (
      pointSegmentDistance(a, c, d) <= radius ||
      pointSegmentDistance(b, c, d) <= radius ||
      pointSegmentDistance(c, a, b) <= radius ||
      pointSegmentDistance(d, a, b) <= radius
    )) return true;
  }
  return false;
}

function orientation(a, b, c) {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

function segmentsIntersect(a, b, c, d) {
  const o1 = orientation(a, b, c);
  const o2 = orientation(a, b, d);
  const o3 = orientation(c, d, a);
  const o4 = orientation(c, d, b);
  const opposite = (u, v) => (u > EPSILON && v < -EPSILON) || (u < -EPSILON && v > EPSILON);
  const onSegment = (p, q, r) =>
    Math.abs(orientation(p, q, r)) <= EPSILON &&
    r.x >= Math.min(p.x, q.x) - EPSILON && r.x <= Math.max(p.x, q.x) + EPSILON &&
    r.y >= Math.min(p.y, q.y) - EPSILON && r.y <= Math.max(p.y, q.y) + EPSILON;
  if (opposite(o1, o2) && opposite(o3, o4)) return true;
  return onSegment(a, b, c) || onSegment(a, b, d) ||
    onSegment(c, d, a) || onSegment(c, d, b);
}

class ObstacleField {
  constructor(obstacles = [], revision = 0) {
    if (!Array.isArray(obstacles)) throw new TypeError('obstacles must be an array');
    if (!Number.isInteger(revision) || revision < 0) throw new RangeError('revision must be a non-negative integer');
    this.revision = revision;
    this.obstacles = Object.freeze(obstacles.map(normalizeObstacle));
    Object.freeze(this);
  }

  withObstacles(obstacles) {
    return new ObstacleField(obstacles, this.revision + 1);
  }

  isBlocked(p, radius = 0) {
    return this.obstacles.some(obstacle => pointBlockedByObstacle(p, obstacle, radius));
  }

  blocksSegment(a, b, radius = 0) {
    return this.obstacles.some(obstacle => segmentBlockedByObstacle(a, b, obstacle, radius));
  }

  predicted(timeSeconds) {
    positiveNumber(timeSeconds, 'timeSeconds', true);
    return new ObstacleField(this.obstacles.map(obstacle => {
      const shift = { x: obstacle.velocity.x * timeSeconds, y: obstacle.velocity.y * timeSeconds };
      if (obstacle.type === 'circle') {
        return { ...obstacle, center: { x: obstacle.center.x + shift.x, y: obstacle.center.y + shift.y } };
      }
      return { ...obstacle, polygon: obstacle.polygon.map(p => ({ x: p.x + shift.x, y: p.y + shift.y })) };
    }), this.revision);
  }
}

class NavigationMesh {
  constructor(data) {
    Object.assign(this, data);
    Object.freeze(this.origin);
    Object.freeze(this.walkable);
    Object.freeze(this.componentIds);
    Object.freeze(this);
  }

  worldToCell(p) {
    const x = Math.floor((p.x - this.origin.x) / this.cellSize);
    const y = Math.floor((p.y - this.origin.y) / this.cellSize);
    if (x < 0 || y < 0 || x >= this.width || y >= this.height) return null;
    return { x, y, index: y * this.width + x };
  }

  cellToWorld(cell) {
    return {
      x: this.origin.x + (cell.x + 0.5) * this.cellSize,
      y: this.origin.y + (cell.y + 0.5) * this.cellSize
    };
  }

  isStaticWalkable(cellOrIndex) {
    const index = typeof cellOrIndex === 'number' ? cellOrIndex : cellOrIndex && cellOrIndex.index;
    return Number.isInteger(index) && index >= 0 && index < this.walkable.length && this.walkable[index] === 1;
  }

  componentAt(cellOrIndex) {
    const index = typeof cellOrIndex === 'number' ? cellOrIndex : cellOrIndex && cellOrIndex.index;
    return Number.isInteger(index) && index >= 0 && index < this.componentIds.length ? this.componentIds[index] : -1;
  }

  neighbors(index, diagonal = true) {
    const x = index % this.width;
    const y = Math.floor(index / this.width);
    const result = [];
    const directions = diagonal
      ? [[1,0,1],[-1,0,1],[0,1,1],[0,-1,1],[1,1,SQRT2],[1,-1,SQRT2],[-1,1,SQRT2],[-1,-1,SQRT2]]
      : [[1,0,1],[-1,0,1],[0,1,1],[0,-1,1]];
    for (const [dx, dy, cost] of directions) {
      const nx = x + dx, ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= this.width || ny >= this.height) continue;
      const next = ny * this.width + nx;
      if (!this.walkable[next]) continue;
      if (dx && dy) {
        if (!this.walkable[y * this.width + nx] || !this.walkable[ny * this.width + x]) continue;
      }
      result.push({ index: next, cost });
    }
    return result;
  }
}

function buildNavigationMesh(options) {
  if (!options || typeof options !== 'object') throw new TypeError('options are required');
  const bounds = options.bounds;
  if (!bounds || !Number.isFinite(bounds.minX) || !Number.isFinite(bounds.minY) ||
      !Number.isFinite(bounds.maxX) || !Number.isFinite(bounds.maxY) ||
      bounds.maxX <= bounds.minX || bounds.maxY <= bounds.minY) {
    throw new RangeError('bounds must have increasing finite min/max coordinates');
  }
  const cellSize = positiveNumber(options.cellSize, 'cellSize');
  const clearance = positiveNumber(options.clearance === undefined ? 0 : options.clearance, 'clearance', true);
  const maxCells = options.maxCells === undefined ? 1000000 : options.maxCells;
  if (!Number.isInteger(maxCells) || maxCells < 1) throw new RangeError('maxCells must be a positive integer');
  const width = Math.ceil((bounds.maxX - bounds.minX) / cellSize);
  const height = Math.ceil((bounds.maxY - bounds.minY) / cellSize);
  if (width * height > maxCells) throw new RangeError('navmesh exceeds maxCells budget');
  const polygons = (options.walkablePolygons || []).map((poly, i) => validatePolygon(poly, 'walkablePolygons[' + i + ']'));
  if (!polygons.length) throw new RangeError('at least one walkable polygon is required');
  const staticObstacles = (options.staticObstacles || []).map(normalizeObstacle);
  const walkable = new Array(width * height).fill(0);
  const origin = { x: bounds.minX, y: bounds.minY };
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const center = { x: origin.x + (x + 0.5) * cellSize, y: origin.y + (y + 0.5) * cellSize };
      const inside = polygons.some(poly =>
        pointInPolygon(center, poly) &&
        (clearance <= 0 || polygonBoundaryDistance(center, poly) + EPSILON >= clearance)
      );
      const blocked = staticObstacles.some(obstacle => pointBlockedByObstacle(center, obstacle, clearance));
      if (inside && !blocked) walkable[y * width + x] = 1;
    }
  }
  const componentIds = new Array(width * height).fill(-1);
  let componentCount = 0;
  for (let i = 0; i < walkable.length; i++) {
    if (!walkable[i] || componentIds[i] !== -1) continue;
    const queue = [i];
    componentIds[i] = componentCount;
    for (let head = 0; head < queue.length; head++) {
      const current = queue[head];
      const x = current % width, y = Math.floor(current / width);
      for (const [dx, dy] of [[1,0],[-1,0],[0,1],[0,-1]]) {
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
        const next = ny * width + nx;
        if (walkable[next] && componentIds[next] === -1) {
          componentIds[next] = componentCount;
          queue.push(next);
        }
      }
    }
    componentCount++;
  }
  return new NavigationMesh({
    origin, width, height, cellSize, clearance, bounds: Object.freeze({ ...bounds }),
    walkable, componentIds, componentCount, staticObstacleCount: staticObstacles.length,
    buildStats: Object.freeze({ totalCells: width * height, walkableCells: walkable.reduce((sum, v) => sum + v, 0), componentCount })
  });
}

class MinHeap {
  constructor() { this.items = []; }
  get size() { return this.items.length; }
  push(item) {
    const a = this.items;
    a.push(item);
    let i = a.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (a[p].priority <= item.priority) break;
      a[i] = a[p]; i = p;
    }
    a[i] = item;
  }
  pop() {
    const a = this.items;
    if (!a.length) return undefined;
    const root = a[0], last = a.pop();
    if (a.length) {
      let i = 0;
      while (true) {
        let child = i * 2 + 1;
        if (child >= a.length) break;
        if (child + 1 < a.length && a[child + 1].priority < a[child].priority) child++;
        if (a[child].priority >= last.priority) break;
        a[i] = a[child]; i = child;
      }
      a[i] = last;
    }
    return root;
  }
}

function nearestStaticCell(mesh, p, maxDistance) {
  let best = null, bestD2 = maxDistance * maxDistance;
  for (let index = 0; index < mesh.walkable.length; index++) {
    if (!mesh.walkable[index]) continue;
    const cell = { x: index % mesh.width, y: Math.floor(index / mesh.width), index };
    const center = mesh.cellToWorld(cell);
    const d2 = distanceSquared(center, p);
    if (d2 < bestD2 || (d2 === bestD2 && (!best || index < best.index))) {
      bestD2 = d2; best = cell;
    }
  }
  return best ? { cell: best, distance: Math.sqrt(bestD2) } : null;
}

function reconstructPath(cameFrom, current) {
  const path = [current];
  while (cameFrom[current] !== -1) {
    current = cameFrom[current];
    path.push(current);
  }
  path.reverse();
  return path;
}

function lineClear(mesh, a, b, obstacles, radius) {
  if (obstacles && obstacles.blocksSegment(a, b, radius)) return false;
  const length = distance(a, b);
  const steps = Math.max(1, Math.ceil(length / (mesh.cellSize * 0.35)));
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const p = { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t };
    const cell = mesh.worldToCell(p);
    if (!cell || !mesh.isStaticWalkable(cell)) return false;
  }
  return true;
}

function smoothPath(mesh, cells, obstacles, radius) {
  if (cells.length <= 2) return cells;
  const points = cells.map(index => mesh.cellToWorld({ x: index % mesh.width, y: Math.floor(index / mesh.width), index }));
  const result = [points[0]];
  let anchor = 0;
  while (anchor < points.length - 1) {
    let next = points.length - 1;
    while (next > anchor + 1 && !lineClear(mesh, points[anchor], points[next], obstacles, radius)) next--;
    result.push(points[next]);
    anchor = next;
  }
  return result;
}

function findPath(mesh, startInput, goalInput, options = {}) {
  if (!(mesh instanceof NavigationMesh)) throw new TypeError('mesh must be a NavigationMesh');
  const start = point(startInput, 'start');
  const goal = point(goalInput, 'goal');
  const obstacles = options.obstacles || new ObstacleField();
  if (!(obstacles instanceof ObstacleField)) throw new TypeError('obstacles must be an ObstacleField');
  const agentRadius = positiveNumber(options.agentRadius === undefined ? 0 : options.agentRadius, 'agentRadius', true);
  const maxSnapDistance = positiveNumber(options.maxSnapDistance === undefined ? mesh.cellSize * 2 : options.maxSnapDistance, 'maxSnapDistance', true);
  const maxExpansions = options.maxExpansions === undefined ? 100000 : options.maxExpansions;
  if (!Number.isInteger(maxExpansions) || maxExpansions < 1) throw new RangeError('maxExpansions must be a positive integer');
  const diagonal = options.diagonal !== false;
  const startCellRaw = mesh.worldToCell(start);
  const goalCellRaw = mesh.worldToCell(goal);
  const startNearest = startCellRaw && mesh.isStaticWalkable(startCellRaw)
    ? { cell: startCellRaw, distance: distance(start, mesh.cellToWorld(startCellRaw)) }
    : nearestStaticCell(mesh, start, maxSnapDistance);
  const goalNearest = goalCellRaw && mesh.isStaticWalkable(goalCellRaw)
    ? { cell: goalCellRaw, distance: distance(goal, mesh.cellToWorld(goalCellRaw)) }
    : nearestStaticCell(mesh, goal, maxSnapDistance);

  const base = { meshRevision: options.meshRevision === undefined ? 0 : options.meshRevision, obstacleRevision: obstacles.revision, requestedStart: start, requestedGoal: goal };
  if (!startNearest) return { ...base, status: 'unreachable', reason: 'start-outside-or-blocked', points: [], cells: [], expanded: 0, cost: Infinity };
  if (!goalNearest) return { ...base, status: 'unreachable', reason: 'goal-outside-or-blocked', points: [], cells: [], expanded: 0, cost: Infinity };
  const startIndex = startNearest.cell.index;
  const goalIndex = goalNearest.cell.index;
  if (obstacles.isBlocked(mesh.cellToWorld(startNearest.cell), agentRadius)) {
    return { ...base, status: 'unreachable', reason: 'start-blocked-by-dynamic-obstacle', points: [], cells: [], expanded: 0, cost: Infinity };
  }
  if (obstacles.isBlocked(mesh.cellToWorld(goalNearest.cell), agentRadius)) {
    return { ...base, status: 'unreachable', reason: 'goal-blocked-by-dynamic-obstacle', points: [], cells: [], expanded: 0, cost: Infinity };
  }

  const count = mesh.walkable.length;
  const gScore = new Array(count).fill(Infinity);
  const cameFrom = new Array(count).fill(-1);
  const closed = new Uint8Array(count);
  const heap = new MinHeap();
  const heuristic = index => {
    const dx = Math.abs(index % mesh.width - goalIndex % mesh.width);
    const dy = Math.abs(Math.floor(index / mesh.width) - Math.floor(goalIndex / mesh.width));
    return diagonal ? Math.max(dx, dy) + (SQRT2 - 1) * Math.min(dx, dy) : dx + dy;
  };
  gScore[startIndex] = 0;
  heap.push({ index: startIndex, priority: heuristic(startIndex) });
  let expanded = 0, bestIndex = startIndex, bestH = heuristic(startIndex);
  let reached = false;
  while (heap.size && expanded < maxExpansions) {
    const current = heap.pop().index;
    if (closed[current]) continue;
    closed[current] = 1;
    expanded++;
    const h = heuristic(current);
    if (h < bestH || (h === bestH && current < bestIndex)) { bestH = h; bestIndex = current; }
    if (current === goalIndex) { bestIndex = current; reached = true; break; }
    const from = mesh.cellToWorld({ x: current % mesh.width, y: Math.floor(current / mesh.width), index: current });
    for (const neighbor of mesh.neighbors(current, diagonal)) {
      const next = neighbor.index;
      if (closed[next]) continue;
      const to = mesh.cellToWorld({ x: next % mesh.width, y: Math.floor(next / mesh.width), index: next });
      if (obstacles.isBlocked(to, agentRadius) || obstacles.blocksSegment(from, to, agentRadius)) continue;
      const tentative = gScore[current] + neighbor.cost;
      if (tentative + EPSILON < gScore[next]) {
        cameFrom[next] = current;
        gScore[next] = tentative;
        heap.push({ index: next, priority: tentative + heuristic(next) });
      }
    }
  }
  const budgetExceeded = !reached && expanded >= maxExpansions && heap.size > 0;
  const pathCells = reconstructPath(cameFrom, bestIndex);
  const rawPoints = pathCells.map(index => mesh.cellToWorld({ x: index % mesh.width, y: Math.floor(index / mesh.width), index }));
  const points = smoothPath(mesh, pathCells, obstacles, agentRadius);
  const status = reached ? 'success' : budgetExceeded ? 'budget_exceeded' : (pathCells.length > 1 ? 'partial' : 'unreachable');
  const reason = reached ? null : budgetExceeded ? 'expansion-budget-exhausted' :
    pathCells.length > 1 ? 'goal-not-reachable-from-start' : 'no-reachable-progress';
  return {
    ...base, status, reason, points, rawPoints, cells: pathCells, expanded,
    cost: gScore[bestIndex], snappedStart: startNearest.distance > EPSILON ? mesh.cellToWorld(startNearest.cell) : null,
    snappedGoal: reached && goalNearest.distance > EPSILON ? mesh.cellToWorld(goalNearest.cell) : null,
    bestReachablePoint: reached ? null : points[points.length - 1],
    goalComponent: mesh.componentAt(goalIndex), startComponent: mesh.componentAt(startIndex)
  };
}

function steer(agentInput, path, obstacles = new ObstacleField(), mesh, options = {}) {
  if (!agentInput || typeof agentInput !== 'object') throw new TypeError('agent is required');
  const position = point(agentInput.position, 'agent.position');
  const velocity = point(agentInput.velocity || { x: 0, y: 0 }, 'agent.velocity');
  const radius = positiveNumber(agentInput.radius === undefined ? 0.25 : agentInput.radius, 'agent.radius', true);
  const maxSpeed = positiveNumber(agentInput.maxSpeed === undefined ? 1 : agentInput.maxSpeed, 'agent.maxSpeed', true);
  if (!Array.isArray(path) || !path.length) return { status: 'no-path', velocity: { x: 0, y: 0 }, target: null, score: Infinity };
  if (!(obstacles instanceof ObstacleField)) throw new TypeError('obstacles must be an ObstacleField');
  const horizon = positiveNumber(options.horizon === undefined ? 1.5 : options.horizon, 'horizon');
  const dt = positiveNumber(options.timeStep === undefined ? 0.15 : options.timeStep, 'timeStep');
  const maxSamples = options.maxSamples === undefined ? 256 : options.maxSamples;
  if (!Number.isInteger(maxSamples) || maxSamples < 1 || maxSamples > 4096) {
    throw new RangeError('maxSamples must be an integer from 1 to 4096');
  }
  const sampleCount = Math.min(maxSamples, Math.max(1, Math.ceil(horizon / dt)));
  const desired = point(path[path.length - 1], 'path endpoint');
  let waypoint = desired;
  const lookAhead = positiveNumber(options.lookAhead === undefined ? maxSpeed * horizon : options.lookAhead, 'lookAhead', true);
  for (const candidate of path) {
    const p = point(candidate, 'path point');
    if (distance(position, p) >= lookAhead) { waypoint = p; break; }
  }
  const preferred = normalize({ x: waypoint.x - position.x, y: waypoint.y - position.y });
  const speeds = [maxSpeed, maxSpeed * 0.65, maxSpeed * 0.3, 0];
  const angles = [0, 0.35, -0.35, 0.7, -0.7, 1.05, -1.05, 1.4, -1.4, Math.PI];
  let best = null;
  for (const speed of speeds) {
    for (const angle of angles) {
      const c = Math.cos(angle), s = Math.sin(angle);
      const direction = { x: preferred.x * c - preferred.y * s, y: preferred.x * s + preferred.y * c };
      const candidateVelocity = { x: direction.x * speed, y: direction.y * speed };
      let collision = false, clearance = Infinity, progress = 0;
      let previous = position;
      let previousTime = 0;
      for (let sample = 1; sample <= sampleCount; sample++) {
        const t = horizon * sample / sampleCount;
        const future = { x: position.x + candidateVelocity.x * t, y: position.y + candidateVelocity.y * t };
        const futureObstacles = obstacles.predicted(t);
        const intervalObstacles = obstacles.predicted((previousTime + t) / 2);
        const segmentBlocked = mesh
          ? !lineClear(mesh, previous, future, intervalObstacles, radius)
          : intervalObstacles.blocksSegment(previous, future, radius);
        if (segmentBlocked || futureObstacles.isBlocked(future, radius)) { collision = true; break; }
        for (const obstacle of futureObstacles.obstacles) {
          const center = obstacle.type === 'circle' ? obstacle.center : obstacle.polygon[0];
          clearance = Math.min(clearance, distance(future, center) - radius - (obstacle.radius || 0));
        }
        progress = distance(position, waypoint) - distance(future, waypoint);
        previous = future;
        previousTime = t;
      }
      if (collision) continue;
      const alignment = 1 - dot(normalize(candidateVelocity), preferred);
      const speedPenalty = 1 - (speed / (maxSpeed || 1));
      const clearancePenalty = clearance === Infinity ? 0 : 1 / Math.max(0.05, clearance + 0.05);
      const inertiaPenalty = distance(candidateVelocity, velocity) / Math.max(maxSpeed, 0.01);
      const score = -progress + alignment * 0.18 + speedPenalty * 0.12 + clearancePenalty * 0.08 + inertiaPenalty * 0.04;
      if (!best || score < best.score) best = { velocity: candidateVelocity, score, clearance, progress };
    }
  }
  if (!best) return { status: 'blocked', velocity: { x: 0, y: 0 }, target: waypoint, score: Infinity };
  return { status: 'steering', ...best, target: waypoint, obstacleRevision: obstacles.revision };
}

module.exports = {
  NavigationMesh,
  ObstacleField,
  buildNavigationMesh,
  findPath,
  steer,
  geometry: Object.freeze({ distance, distanceSquared, pointInPolygon, pointSegmentDistance, segmentsIntersect })
};
