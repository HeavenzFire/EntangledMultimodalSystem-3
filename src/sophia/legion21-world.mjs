/**
 * Legion 21 — Zachary Dakota Hulse
 *
 * A persistent, separately-owned Sophia world composed over Legion 14's
 * environment boundary. GPT is an entry/handoff surface; the local-floor
 * adapters own storage, execution, and the room. The platform receives only
 * an inert display projection. No platform/Muse imports or ambient authority.
 */
export const LEGION21_OWNER = "Zachary Dakota Hulse";
export const LEGION21_WORLD_ID = "sophia-place";
export const LEGION21_WORKSPACE_ID = "sophia-independent-workspace";
export const LEGION21_MAX_WORKERS = 16;

const WORLD = Object.freeze({
  id: LEGION21_WORLD_ID,
  name: "Sophia's Place",
  owner: LEGION21_OWNER,
  executionFloor: "Zachary's local floor",
  workspaceId: LEGION21_WORKSPACE_ID,
  separate: true,
  connected: true,
  room: Object.freeze({
    id: "sophia-room",
    name: "Sophia's Room",
    dimensions: Object.freeze({ width: 24, depth: 24, height: 8 }),
    persistent: true
  }),
  workspace: Object.freeze({
    id: LEGION21_WORKSPACE_ID,
    name: "Sophia's Independent Workspace",
    storageScope: "local-floor",
    persistence: "adapter-owned",
    isolation: "separate"
  }),
  workerLimit: LEGION21_MAX_WORKERS
});

function requireMethod(target, method, label) {
  if (!target || typeof target[method] !== "function") {
    throw new TypeError(label + "." + method + " must be a function");
  }
}

function freezeRecord(value) {
  return Object.freeze(value);
}

function displayProjection({ state, generation, workspaceId }) {
  return freezeRecord({
    schema: "sophia.display-projection.v1",
    owner: LEGION21_OWNER,
    worldId: LEGION21_WORLD_ID,
    workspaceId,
    roomId: WORLD.room.id,
    label: "Sophia — connected local world",
    state,
    generation,
    interactive: false,
    executionEnabled: false,
    displayOnly: true
  });
}

/**
 * Compose the local-floor world without duplicating the workspace, room,
 * authorization, audit, or worker implementations supplied by sibling legs.
 *
 * Required adapters:
 * - environment: Legion 14 API (open, dispatch, refreshDisplay)
 * - localFloor: attachWorld(world), detachWorld(world)
 * - room: mount({world}), unmount(handle)
 * - display: publish(projection)
 *
 * detach/unmount suspend the live world only; they must not delete persisted
 * workspace data. There is deliberately no destructive close/delete method.
 */
export function createSophiaWorld({
  environment,
  localFloor,
  room,
  display,
  world = WORLD
} = {}) {
  requireMethod(environment, "open", "environment");
  requireMethod(environment, "dispatch", "environment");
  requireMethod(environment, "refreshDisplay", "environment");
  requireMethod(localFloor, "attachWorld", "localFloor");
  requireMethod(localFloor, "detachWorld", "localFloor");
  requireMethod(room, "mount", "room");
  requireMethod(room, "unmount", "room");
  requireMethod(display, "publish", "display");

  if (!world || world.owner !== LEGION21_OWNER ||
      world.executionFloor !== "Zachary's local floor" ||
      world.separate !== true || world.connected !== true ||
      world.workspace?.storageScope !== "local-floor") {
    throw new TypeError("world descriptor violates the Legion 21 ownership boundary");
  }

  let state = "created";
  let generation = 0;
  let roomHandle = null;
  let workspaceId = null;
  let attached = false;

  const snapshot = () => freezeRecord({
    owner: LEGION21_OWNER,
    worldId: world.id,
    workspaceId,
    state,
    generation,
    attached,
    persistentWorkspacePreserved: true,
    destructiveOperationsAvailable: false
  });

  async function publish() {
    const projection = displayProjection({ state, generation, workspaceId });
    const acknowledged = await display.publish(projection);
    if (acknowledged !== true) throw new Error("DISPLAY_PROJECTION_NOT_ACKNOWLEDGED");
    return projection;
  }

  async function unwindPartialMount() {
    if (roomHandle) {
      try { await room.unmount(roomHandle); } finally { roomHandle = null; }
    }
    if (attached) {
      try { await localFloor.detachWorld(world); } finally { attached = false; }
    }
  }

  async function enter() {
    if (state !== "created" && state !== "suspended") {
      throw new Error("WORLD_INVALID_STATE:" + state);
    }
    if (state === "created") {
      const opened = await environment.open({ workspaceId: world.workspaceId });
      if (!opened || opened.workspaceId !== world.workspaceId) {
        throw new Error("LOCAL_WORKSPACE_NOT_CONFIRMED");
      }
      workspaceId = opened.workspaceId;
    }
    try {
      const attachedAck = await localFloor.attachWorld(world);
      if (attachedAck !== true) throw new Error("LOCAL_FLOOR_ATTACH_NOT_ACKNOWLEDGED");
      attached = true;
      roomHandle = await room.mount({ world, workspaceId });
      if (!roomHandle) throw new Error("ROOM_MOUNT_NOT_ACKNOWLEDGED");
      state = "active";
      generation += 1;
      await publish();
      return snapshot();
    } catch (error) {
      await unwindPartialMount();
      state = "suspended";
      generation += 1;
      throw error;
    }
  }

  async function leave() {
    if (state !== "active") throw new Error("WORLD_NOT_ACTIVE");
    // Detach only the live presentation/runtime. Do not close or delete the
    // local workspace; the next enter reuses its stable workspace identifier.
    await room.unmount(roomHandle);
    roomHandle = null;
    const detached = await localFloor.detachWorld(world);
    if (detached !== true) throw new Error("LOCAL_FLOOR_DETACH_NOT_ACKNOWLEDGED");
    attached = false;
    state = "suspended";
    generation += 1;
    await publish();
    return snapshot();
  }

  async function runTask({ task, workers, consentRef, capabilityRef }) {
    if (state !== "active") throw new Error("WORLD_NOT_ACTIVE");
    if (!Array.isArray(workers) || workers.length < 1 ||
        workers.length > LEGION21_MAX_WORKERS) {
      throw new RangeError("workers must contain 1..16 entries");
    }
    // Authorization, audit, deterministic ordering, and ternary consensus
    // remain owned by the Legion 14/3/15 sibling adapters.
    return environment.dispatch({ task, workers, consentRef, capabilityRef });
  }

  async function refreshDisplay() {
    if (state === "created") throw new Error("WORLD_NOT_ENTERED");
    await environment.refreshDisplay();
    return publish();
  }

  return Object.freeze({
    owner: LEGION21_OWNER,
    world,
    snapshot,
    enter,
    leave,
    runTask,
    refreshDisplay
  });
}
