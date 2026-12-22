'use strict';

function finitePoint(point) {
  return point && Number.isFinite(point.x) && Number.isFinite(point.z);
}

function pointInPolygon(point, polygon) {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const a = polygon[i], b = polygon[j];
    const crosses = ((a.z > point.z) !== (b.z > point.z)) &&
      (point.x < ((b.x - a.x) * (point.z - a.z)) / ((b.z - a.z) || Number.EPSILON) + a.x);
    if (crosses) inside = !inside;
  }
  return inside;
}

function nearestOnSegment(p, a, b) {
  const dx = b.x - a.x, dz = b.z - a.z;
  const lengthSq = dx * dx + dz * dz;
  const t = lengthSq === 0 ? 0 : Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.z - a.z) * dz) / lengthSq));
  return { x: a.x + t * dx, z: a.z + t * dz };
}

/**
 * Best-effort app-space guardian. WebXR does not expose a universal physical
 * room boundary; boundsGeometry exists only for bounded reference spaces.
 * Never treat this as a replacement for the headset vendor's safety system.
 */
class GuardianBoundary {
  constructor({ margin = 0.35, onChange = null } = {}) {
    if (!Number.isFinite(margin) || margin < 0) throw new TypeError('margin must be a non-negative number');
    this.margin = margin;
    this.onChange = typeof onChange === 'function' ? onChange : () => {};
    this.polygon = [];
    this.available = false;
    this.lastWarning = false;
  }

  updateFromReferenceSpace(referenceSpace) {
    const bounds = referenceSpace && referenceSpace.boundsGeometry;
    if (!bounds || bounds.length < 3) {
      this.polygon = [];
      this.available = false;
      this._setWarning(false, 'boundary-unavailable');
      return false;
    }
    this.polygon = Array.from(bounds, (p) => ({ x: p.x, z: p.z }));
    this.available = this.polygon.every(finitePoint);
    if (!this.available) this.polygon = [];
    return this.available;
  }

  contains(point) {
    return this.available && finitePoint(point) && pointInPolygon(point, this.polygon);
  }

  distanceToBoundary(point) {
    if (!this.available || !finitePoint(point)) return null;
    let minimum = Infinity;
    for (let i = 0; i < this.polygon.length; i += 1) {
      const nearest = nearestOnSegment(point, this.polygon[i], this.polygon[(i + 1) % this.polygon.length]);
      minimum = Math.min(minimum, Math.hypot(point.x - nearest.x, point.z - nearest.z));
    }
    return minimum;
  }

  evaluate(point) {
    if (!this.available || !finitePoint(point)) return { available: false, inside: null, warning: false, distance: null };
    const inside = this.contains(point);
    const distance = this.distanceToBoundary(point);
    const warning = !inside || distance <= this.margin;
    this._setWarning(warning, !inside ? 'outside-boundary' : warning ? 'near-boundary' : 'clear', distance);
    return { available: true, inside, warning, distance };
  }

  constrain(position, inset = this.margin) {
    if (!this.available || !finitePoint(position)) return { constrained: false, position };
    if (this.contains(position) && this.distanceToBoundary(position) >= inset) {
      return { constrained: false, position };
    }
    let best = null, bestDistance = Infinity;
    for (let i = 0; i < this.polygon.length; i += 1) {
      const a = this.polygon[i], b = this.polygon[(i + 1) % this.polygon.length];
      const edge = nearestOnSegment(position, a, b);
      const center = this.polygon.reduce((sum, p) => ({ x: sum.x + p.x / this.polygon.length, z: sum.z + p.z / this.polygon.length }), { x: 0, z: 0 });
      const dx = center.x - edge.x, dz = center.z - edge.z, len = Math.hypot(dx, dz) || 1;
      const candidate = { x: edge.x + dx / len * inset, z: edge.z + dz / len * inset };
      const distance = Math.hypot(position.x - candidate.x, position.z - candidate.z);
      if (distance < bestDistance && this.contains(candidate)) { best = candidate; bestDistance = distance; }
    }
    if (!best) return { constrained: true, position: { x: position.x, z: position.z }, blocked: true };
    return { constrained: true, position: best, blocked: false };
  }

  _setWarning(active, reason, distance = null) {
    if (active !== this.lastWarning || reason !== this._lastReason) {
      this.lastWarning = active;
      this._lastReason = reason;
      this.onChange({ warning: active, reason, distance });
    }
  }
}

module.exports = { GuardianBoundary, pointInPolygon, nearestOnSegment };
