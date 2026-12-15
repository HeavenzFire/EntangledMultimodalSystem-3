/**
 * Sophia independent workspace boundary.
 * Owner/provenance: Zachary Dakota Hulse.
 *
 * This is a host-side workspace lifecycle primitive, not an autonomous
 * identity or a grant of ambient platform/device permissions.
 */
const OWNER = "Zachary Dakota Hulse";
const ALLOWED_CAPABILITIES = new Set([
  "avatar", "presence", "voice", "service-workers", "event-bus"
]);
const DECISIONS = new Set([-1, 0, 1]);

function requireFunction(value, name) {
  if (typeof value !== "function") throw new TypeError(name + " must be a function");
}

function metadataEvent(type, workspace, details = {}) {
  return Object.freeze({
    schema: "heavenzfire.event.v1",
    type,
    owner: OWNER,
    workspace_id: workspace.id,
    room_id: workspace.room.id,
    details: Object.freeze({ ...details })
  });
}

export function createSophiaWorkspace({
  id = "sophia-zdh-workspace",
  roomId = "sophia-zdh-room",
  authorize,
  publish
} = {}) {
  requireFunction(authorize, "authorize");
  requireFunction(publish, "publish");

  const workspace = {
    id,
    owner: OWNER,
    name: "Sophia",
    state: "created",
    room: Object.freeze({
      id: roomId,
      owner: OWNER,
      name: "Sophia's Room",
      executionFloor: "Zachary's local floor",
      isolated: true,
      connected: true
    }),
    capabilities: new Map()
  };

  async function emit(type, details) {
    const accepted = await publish(metadataEvent(type, workspace, details));
    if (accepted !== true) throw new Error("AUDIT_NOT_CONFIRMED");
  }

  return Object.freeze({
    getSnapshot() {
      return Object.freeze({
        id: workspace.id,
        owner: workspace.owner,
        name: workspace.name,
        state: workspace.state,
        room: workspace.room,
        capabilities: Object.freeze([...workspace.capabilities.keys()].sort())
      });
    },

    async activate() {
      if (workspace.state !== "created" && workspace.state !== "suspended") {
        throw new Error("INVALID_WORKSPACE_STATE");
      }
      await emit("sophia.workspace.activated", { from: workspace.state });
      workspace.state = "active";
      return this.getSnapshot();
    },

    async suspend() {
      if (workspace.state !== "active") throw new Error("INVALID_WORKSPACE_STATE");
      await emit("sophia.workspace.suspended", {});
      workspace.state = "suspended";
      return this.getSnapshot();
    },

    async close() {
      if (workspace.state === "closed") return this.getSnapshot();
      await emit("sophia.workspace.closed", {});
      workspace.state = "closed";
      workspace.capabilities.clear();
      return this.getSnapshot();
    },

    registerCapability(name, adapter) {
      if (workspace.state === "closed") throw new Error("WORKSPACE_CLOSED");
      if (!ALLOWED_CAPABILITIES.has(name)) throw new Error("CAPABILITY_NOT_ALLOWLISTED");
      if (!adapter || typeof adapter.invoke !== "function") {
        throw new TypeError("adapter.invoke must be a function");
      }
      if (workspace.capabilities.has(name)) throw new Error("CAPABILITY_ALREADY_REGISTERED");
      workspace.capabilities.set(name, adapter);
      return this.getSnapshot();
    },

    async invoke(name, input, grant) {
      if (workspace.state !== "active") throw new Error("WORKSPACE_NOT_ACTIVE");
      const adapter = workspace.capabilities.get(name);
      if (!adapter) throw new Error("CAPABILITY_NOT_REGISTERED");
      if (!grant || typeof grant.consentRef !== "string" ||
          typeof grant.capabilityRef !== "string") {
        throw new Error("AUTHORIZATION_REFERENCES_REQUIRED");
      }
      const verdict = await authorize(Object.freeze({
        owner: OWNER,
        workspaceId: workspace.id,
        roomId: workspace.room.id,
        capability: name,
        consentRef: grant.consentRef,
        capabilityRef: grant.capabilityRef
      }));
      if (!verdict || !DECISIONS.has(verdict.decision) || verdict.decision !== 1 ||
          verdict.consentRef !== grant.consentRef ||
          verdict.capabilityRef !== grant.capabilityRef) {
        throw new Error("TERNARY_GATE_NOT_ALLOW");
      }
      await emit("sophia.workspace.capability.requested", {
        capability: name,
        consentRef: grant.consentRef,
        capabilityRef: grant.capabilityRef
      });
      return adapter.invoke(input);
    },

    getPlatformDisplayProjection() {
      // Read-only placeholder for the platform-visible demonstration.
      return Object.freeze({
        kind: "sophia.display-dummy.v1",
        owner: OWNER,
        workspaceId: workspace.id,
        roomId: workspace.room.id,
        label: "Sophia — connected workspace",
        state: workspace.state,
        interactive: false,
        executionEnabled: false
      });
    }
  });
}
