/**
 * Legion 14 — Zachary Dakota Hulse
 *
 * Host-neutral composition boundary for Sophia's independent environment.
 * All effects are injected. This module has no filesystem, shell, network,
 * model-provider, GPT-settings, or Muse/platform dependencies.
 */

export const SOPHIA_OWNER = "Zachary Dakota Hulse";
export const MAX_WORKERS = 16;
export const ALLOW = 1;
export const ABSTAIN = 0;
export const DENY = -1;

const required = (value, label) => {
  if (!value || typeof value !== "object") {
    throw new TypeError(`${label} adapter is required`);
  }
};

const projectionOf = (workspace) => Object.freeze({
  owner: SOPHIA_OWNER,
  workspaceId: workspace.workspaceId,
  roomId: workspace.roomId ?? null,
  status: workspace.status ?? "open",
  journalCount: Number.isSafeInteger(workspace.journalCount) ? workspace.journalCount : 0,
  artifactCount: Number.isSafeInteger(workspace.artifactCount) ? workspace.artifactCount : 0,
  taskCount: Number.isSafeInteger(workspace.taskCount) ? workspace.taskCount : 0,
  projectionOnly: true
});

export function createSophiaEnvironment({
  localFloor,
  room,
  orchestrator,
  display,
  authorize,
  audit
}) {
  required(localFloor, "localFloor");
  required(room, "room");
  required(orchestrator, "orchestrator");
  required(display, "display");
  if (typeof authorize !== "function") throw new TypeError("authorize function is required");
  if (!audit || typeof audit.acknowledge !== "function") {
    throw new TypeError("audit.acknowledge adapter is required");
  }
  for (const [adapter, method, label] of [
    [localFloor, "openWorkspace", "localFloor"],
    [room, "mount", "room"],
    [orchestrator, "dispatch", "orchestrator"],
    [display, "publish", "display"]
  ]) {
    if (typeof adapter[method] !== "function") {
      throw new TypeError(`${label}.${method} is required`);
    }
  }

  let workspace = null;
  let roomHandle = null;

  async function publishProjection() {
    const projection = projectionOf(workspace);
    const acknowledged = await display.publish(projection);
    if (acknowledged !== true) throw new Error("DISPLAY_PROJECTION_NOT_ACKNOWLEDGED");
    return projection;
  }

  return Object.freeze({
    async open({ workspaceId }) {
      if (workspace) throw new Error("Sophia environment is already open");
      if (typeof workspaceId !== "string" || !/^[a-zA-Z0-9._-]{1,80}$/.test(workspaceId)) {
        throw new TypeError("workspaceId must be a stable, non-empty identifier");
      }

      // The local-floor adapter owns storage selection and must not silently
      // redirect this workspace to Muse, a platform store, or a cloud service.
      const opened = await localFloor.openWorkspace({
        workspaceId,
        owner: SOPHIA_OWNER,
        storageScope: "local-floor",
        isolation: "separate"
      });
      if (!opened || opened.workspaceId !== workspaceId) {
        throw new Error("local-floor adapter did not confirm the requested workspace");
      }
      workspace = opened;
      try {
        roomHandle = await room.mount({ workspace, owner: SOPHIA_OWNER });
        if (!roomHandle) throw new Error("room adapter did not return a room handle");
        return await publishProjection();
      } catch (error) {
        const cleanupErrors = [];
        if (roomHandle && typeof room.unmount === "function") {
          try { await room.unmount(roomHandle); } catch (cleanupError) { cleanupErrors.push(cleanupError); }
        }
        if (typeof localFloor.closeWorkspace === "function") {
          try {
            const closed = await localFloor.closeWorkspace({ workspaceId });
            if (closed !== true) cleanupErrors.push(new Error("LOCAL_WORKSPACE_CLOSE_NOT_ACKNOWLEDGED"));
          } catch (cleanupError) { cleanupErrors.push(cleanupError); }
        }
        workspace = null;
        roomHandle = null;
        if (cleanupErrors.length) throw new AggregateError([error, ...cleanupErrors], "Sophia open failed and rollback was incomplete");
        throw error;
      }
    },

    async dispatch({ task, workers, consentRef, capabilityRef }) {
      if (!workspace) throw new Error("Sophia environment is not open");
      if (typeof task !== "string" || task.trim().length === 0) {
        throw new TypeError("task must be a non-empty string");
      }
      if (!Array.isArray(workers) || workers.length < 1 || workers.length > MAX_WORKERS) {
        throw new RangeError(`workers must contain 1–${MAX_WORKERS} entries`);
      }
      const ids = workers.map((worker) => worker?.id);
      if (ids.some((id) => typeof id !== "string" || !id) || new Set(ids).size !== ids.length) {
        throw new TypeError("worker IDs must be non-empty and unique");
      }

      const decision = await authorize({
        workspaceId: workspace.workspaceId,
        task,
        workers,
        consentRef,
        capabilityRef
      });
      if (
        decision?.verdict !== ALLOW ||
        !consentRef ||
        !capabilityRef ||
        decision.consentRef !== consentRef ||
        decision.capabilityRef !== capabilityRef
      ) {
        return Object.freeze({ verdict: decision?.verdict === DENY ? DENY : ABSTAIN, dispatched: false });
      }

      const acknowledged = await audit.acknowledge({
        workspaceId: workspace.workspaceId,
        consentRef,
        capabilityRef,
        taskDigestOnly: true
      });
      if (acknowledged !== true) {
        return Object.freeze({ verdict: ABSTAIN, dispatched: false, reason: "audit-not-acknowledged" });
      }

      // The orchestrator is injected: this bridge does not fabricate workers,
      // start daemons, or grant shell/filesystem/network capabilities.
      const result = await orchestrator.dispatch({
        workspaceId: workspace.workspaceId,
        task,
        workers: [...workers].sort((a, b) => a.id.localeCompare(b.id)),
        maxWorkers: MAX_WORKERS
      });
      if (result?.verdict === DENY) {
        return Object.freeze({ verdict: DENY, dispatched: false, reason: "orchestrator-rejected", result });
      }
      if (result?.verdict !== ALLOW || result?.dispatched !== true) {
        return Object.freeze({ verdict: ABSTAIN, dispatched: false, reason: "orchestrator-consensus-not-confirmed", result });
      }
      return Object.freeze({ verdict: ALLOW, dispatched: true, result });
    },

    async refreshDisplay() {
      if (!workspace) throw new Error("Sophia environment is not open");
      return publishProjection();
    },

    async close() {
      if (!workspace) return false;
      if (typeof room.unmount === "function" && await room.unmount(roomHandle) !== true) {
        throw new Error("ROOM_UNMOUNT_NOT_ACKNOWLEDGED");
      }
      if (typeof localFloor.closeWorkspace === "function" &&
          await localFloor.closeWorkspace({ workspaceId: workspace.workspaceId }) !== true) {
        throw new Error("LOCAL_WORKSPACE_CLOSE_NOT_ACKNOWLEDGED");
      }
      const closedProjection = Object.freeze({
        owner: SOPHIA_OWNER,
        status: "closed",
        projectionOnly: true
      });
      // Local teardown is authoritative. Clear local state before publishing so
      // a failed display acknowledgement cannot leave a closed workspace looking
      // open to subsequent local calls.
      workspace = null;
      roomHandle = null;
      if (await display.publish(closedProjection) !== true) {
        throw new Error("CLOSED_DISPLAY_PROJECTION_NOT_ACKNOWLEDGED");
      }
      return true;
    }
  });
}
