"use strict";
const KEYS = new Set([
  "simulationTime",
  "timeScale",
  "fixedDelta",
  "droppedSteps",
]);
const TRANSITIONS = Object.freeze({
  created: new Set(["ready", "disposed"]),
  ready: new Set(["running", "disposed"]),
  running: new Set(["paused", "ready", "disposed"]),
  paused: new Set(["running", "ready", "disposed"]),
  disposed: new Set(),
});
class RoomStateStore {
  #status = "created";
  #revision = 0;
  #listeners = new Set();
  #values;
  constructor(initial = {}) {
    this.#assertKeys(initial);
    this.#values = {
      simulationTime: 0,
      timeScale: 1,
      fixedDelta: 1 / 60,
      droppedSteps: 0,
      ...initial,
    };
    this.#validate(this.#values);
  }
  get status() {
    return this.#status;
  }
  get revision() {
    return this.#revision;
  }
  snapshot() {
    return Object.freeze({
      status: this.#status,
      revision: this.#revision,
      ...this.#values,
    });
  }
  transition(next) {
    if (!TRANSITIONS[this.#status]?.has(next))
      throw new Error(`Invalid room transition: ${this.#status} -> ${next}`);
    this.#status = next;
    this.#publish();
    return this.snapshot();
  }
  update(patch) {
    if (this.#status === "disposed") throw new Error("Room state is disposed");
    if (!patch || typeof patch !== "object" || Array.isArray(patch))
      throw new TypeError("state patch must be an object");
    this.#assertKeys(patch);
    const next = { ...this.#values, ...patch };
    this.#validate(next);
    this.#values = next;
    this.#publish();
    return this.snapshot();
  }
  subscribe(fn) {
    if (typeof fn !== "function")
      throw new TypeError("listener must be a function");
    if (this.#status === "disposed") throw new Error("Room state is disposed");
    this.#listeners.add(fn);
    return () => this.#listeners.delete(fn);
  }
  dispose() {
    if (this.#status !== "disposed") this.transition("disposed");
    this.#listeners.clear();
  }
  #assertKeys(value) {
    for (const key of Object.keys(value))
      if (!KEYS.has(key))
        throw new TypeError(`Unknown room state field: ${key}`);
  }
  #validate(v) {
    if (!Number.isFinite(v.timeScale) || v.timeScale < 0 || v.timeScale > 4)
      throw new RangeError("timeScale must be finite and within [0, 4]");
    if (
      !Number.isFinite(v.fixedDelta) ||
      v.fixedDelta <= 0 ||
      v.fixedDelta > 0.1
    )
      throw new RangeError("fixedDelta must be finite and within (0, 0.1]");
    if (!Number.isFinite(v.simulationTime) || v.simulationTime < 0)
      throw new RangeError("simulationTime must be finite and non-negative");
    if (!Number.isInteger(v.droppedSteps) || v.droppedSteps < 0)
      throw new RangeError("droppedSteps must be a non-negative integer");
  }
  #publish() {
    this.#revision++;
    const s = this.snapshot();
    for (const fn of [...this.#listeners]) fn(s);
  }
}
module.exports = { RoomStateStore };