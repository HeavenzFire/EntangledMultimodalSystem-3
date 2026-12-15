/**
 * Sophia's independent workspace boundary.
 * Owner: Zachary Dakota Hulse.
 *
 * This module creates a host-composed workspace separate from any platform
 * display projection. It does not grant shell, filesystem, network, or model
 * access by itself; those capabilities must be explicitly supplied by the
 * local host bridge and approved with an exact ternary +1 decision.
 */
export const TERNARY = Object.freeze({ DENY: -1, ABSTAIN: 0, ALLOW: 1 });
export const SOPHIA_OWNER = "Zachary Dakota Hulse";

function deepFreeze(value) {
  if (value && typeof value === "object" && !Object.isFrozen(value)) {
    for (const child of Object.values(value)) deepFreeze(child);
    Object.freeze(value);
  }
  return value;
}

function freezeSnapshot(value) {
  return deepFreeze(structuredClone(value));
}

export class SophiaEnvironment {
  #roomFactory;
  #displaySink;
  #room = null;
  #bridge = null;
  #status = "dormant";
  #revision = 0;
  #listeners = new Set();

  constructor({
    owner = SOPHIA_OWNER,
    workspaceId,
    roomFactory,
    displaySink = null,
  } = {}) {
    if (owner !== SOPHIA_OWNER) throw new Error("Workspace owner mismatch");
    if (typeof workspaceId !== "string" || !workspaceId.trim())
      throw new TypeError("workspaceId must be a non-empty string");
    if (typeof roomFactory !== "function")
      throw new TypeError("roomFactory is required");
    if (displaySink !== null && typeof displaySink !== "function")
      throw new TypeError("displaySink must be a function");
    this.owner = owner;
    this.workspaceId = workspaceId;
    this.#roomFactory = roomFactory;
    this.#displaySink = displaySink;
  }

  get status() { return this.#status; }
  get room() { return this.#room; }

  subscribe(listener) {
    if (typeof listener !== "function") throw new TypeError("listener required");
    this.#listeners.add(listener);
    return () => this.#listeners.delete(listener);
  }

  #publish(type, details = {}) {
    this.#revision += 1;
    const event = freezeSnapshot({
      type,
      owner: this.owner,
      workspaceId: this.workspaceId,
      revision: this.#revision,
      status: this.#status,
      ...details,
    });
    for (const listener of [...this.#listeners]) {
      try { listener(event); } catch { /* observers cannot break the workspace */ }
    }
    return event;
  }

  /** Create Sophia's room instance; never reuse the platform display object. */
  enter() {
    if (this.#status === "active") return this.#room;
    if (this.#status === "closed") throw new Error("Workspace is closed");
    const room = this.#roomFactory({
      owner: this.owner,
      workspaceId: this.workspaceId,
      mode: "independent-local-workspace",
    });
    if (!room || typeof room !== "object")
      throw new TypeError("roomFactory must return a room object");
    this.#room = room;
    this.#status = "active";
    this.#publish("workspace.entered");
    this.publishDisplaySnapshot();
    return room;
  }

  /** Attach a local-floor bridge. The bridge is inert until explicitly called. */
  connectLocalBridge(bridge) {
    if (this.#status === "closed") throw new Error("Workspace is closed");
    if (!bridge || typeof bridge.authorize !== "function" ||
        typeof bridge.execute !== "function")
      throw new TypeError("bridge requires authorize() and execute()");
    this.#bridge = bridge;
    this.#publish("workspace.local_bridge_connected");
  }

  disconnectLocalBridge() {
    this.#bridge = null;
    this.#publish("workspace.local_bridge_disconnected");
  }

  /**
   * Invoke a host-provided local capability only after exact +1 authorization.
   * The bridge decides what capabilities exist; no arbitrary shell primitive
   * is provided by this package.
   */
  async invokeLocal(capability, action, payload) {
    if (this.#status !== "active") throw new Error("Workspace is not active");
    if (!this.#bridge) throw new Error("Local bridge is not connected");
    if (typeof capability !== "string" || !capability.trim() ||
        typeof action !== "string" || !action.trim())
      throw new TypeError("capability and action are required");
    const request = freezeSnapshot({
      owner: this.owner,
      workspaceId: this.workspaceId,
      capability,
      action,
      payload,
    });
    const authorization = await this.#bridge.authorize(request);
    if (authorization?.decision !== TERNARY.ALLOW ||
        authorization?.owner !== this.owner ||
        authorization?.workspaceId !== this.workspaceId) {
      this.#publish("workspace.capability_blocked", {
        capability,
        decision: authorization?.decision ?? TERNARY.ABSTAIN,
      });
      throw new Error("Local capability denied or not explicitly authorized");
    }
    const result = await this.#bridge.execute(request);
    this.#publish("workspace.capability_completed", { capability, action });
    return result;
  }

  /** Read-only projection for the platform's visible/dummy display version. */
  publishDisplaySnapshot() {
    if (!this.#displaySink) return null;
    const snapshot = freezeSnapshot({
      owner: this.owner,
      workspaceId: this.workspaceId,
      kind: "display-projection",
      readOnly: true,
      status: this.#status,
      revision: this.#revision,
      room: {
        available: Boolean(this.#room),
        name: this.#room?.name ?? "Sophia",
      },
      capabilities: [],
    });
    this.#displaySink(snapshot);
    return snapshot;
  }

  leave() {
    if (this.#status !== "active") return false;
    this.#status = "dormant";
    this.#room?.stop?.();
    this.#room = null;
    this.#publish("workspace.left");
    this.publishDisplaySnapshot();
    return true;
  }

  close() {
    if (this.#status === "closed") return false;
    this.#room?.stop?.();
    this.#room?.dispose?.();
    this.#room = null;
    this.#bridge = null;
    this.#status = "closed";
    this.#publish("workspace.closed");
    this.publishDisplaySnapshot();
    this.#listeners.clear();
    return true;
  }
}
