"use strict";
const THREE = require("three");
class BoxBoundary {
  constructor({
    min = [-12, 0, -12],
    max = [12, 8, 12],
    restitution = 0,
  } = {}) {
    if (
      !Array.isArray(min) ||
      !Array.isArray(max) ||
      min.length !== 3 ||
      max.length !== 3 ||
      ![...min, ...max].every(Number.isFinite)
    )
      throw new TypeError("Boundary min/max must be three finite numbers");
    if (min.some((v, i) => v >= max[i]))
      throw new RangeError("Boundary min must be below max on every axis");
    if (!Number.isFinite(restitution) || restitution < 0 || restitution > 1)
      throw new RangeError("restitution must be within [0, 1]");
    this.box = new THREE.Box3(
      new THREE.Vector3(...min),
      new THREE.Vector3(...max)
    );
    this.restitution = restitution;
  }
  #radius(radius) {
    if (!Number.isFinite(radius) || radius < 0)
      throw new RangeError("radius must be finite and non-negative");
    return radius;
  }
  containsPoint(p, radius = 0) {
    const r = this.#radius(radius);
    return (
      p.x >= this.box.min.x + r &&
      p.x <= this.box.max.x - r &&
      p.y >= this.box.min.y + r &&
      p.y <= this.box.max.y - r &&
      p.z >= this.box.min.z + r &&
      p.z <= this.box.max.z - r
    );
  }
  constrain(position, velocity, radius = 0) {
    const r = this.#radius(radius),
      contacts = [];
    for (const axis of ["x", "y", "z"]) {
      const low = this.box.min[axis] + r,
        high = this.box.max[axis] - r;
      if (low > high)
        throw new RangeError("Actor radius exceeds boundary dimensions");
      if (position[axis] < low) {
        position[axis] = low;
        if (velocity[axis] < 0)
          velocity[axis] = -velocity[axis] * this.restitution;
        contacts.push({ axis, side: "min" });
      } else if (position[axis] > high) {
        position[axis] = high;
        if (velocity[axis] > 0)
          velocity[axis] = -velocity[axis] * this.restitution;
        contacts.push({ axis, side: "max" });
      }
    }
    return contacts;
  }
}
module.exports = { BoxBoundary };