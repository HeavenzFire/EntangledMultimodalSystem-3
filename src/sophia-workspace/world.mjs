/**
 * Sophia World Portal — Legion 10
 * Owner/provenance: Zachary Dakota Hulse.
 * Composes the independent workspace contract with explicit local-floor,
 * bounded service-worker, and display-only adapters. No ambient OS authority.
 */
export const SOPHIA_WORLD_OWNER = "Zachary Dakota Hulse";
export const SOPHIA_WORLD_MAX_WORKERS = 16;
const WORLD_ROOM = Object.freeze({
  id: "sophia-place", name: "Sophia's Place", kind: "private-workspace",
  owner: SOPHIA_WORLD_OWNER, executionFloor: "Zachary's local floor",
  separate: true, connected: true,
  dimensions: Object.freeze({ width: 24, depth: 24, height: 8 }),
});
function requireMethod(target, method, label) {
  if (!target || typeof target[method] !== "function") throw new TypeError(label + "." + method + " must be a function");
}
function deepFreeze(value, seen = new WeakSet()) {
  if (!value || typeof value !== "object" || seen.has(value)) return value;
  seen.add(value);
  Object.freeze(value);
  for (const child of Object.values(value)) deepFreeze(child, seen);
  return value;
}
function cloneFrozen(value) {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new TypeError("expected a record");
  return deepFreeze(structuredClone(value));
}
export function createSophiaWorld({ workspace, localFloor, workerAdapter, display, workerCount, room = WORLD_ROOM } = {}) {
  for (const method of ["activate", "suspend", "close", "invoke", "getPlatformDisplayProjection"]) requireMethod(workspace, method, "workspace");
  requireMethod(localFloor, "mount", "localFloor");
  requireMethod(localFloor, "unmount", "localFloor");
  requireMethod(workerAdapter, "invoke", "workerAdapter");
  if (display !== undefined) requireMethod(display, "render", "display");
  if (!Number.isInteger(workerCount) || workerCount < 1 || workerCount > SOPHIA_WORLD_MAX_WORKERS) throw new RangeError("workerCount must be within 1..16");
  const roomCopy = cloneFrozen(room);
  if (typeof roomCopy.id !== "string" || !roomCopy.id.trim()) throw new TypeError("room.id must be a non-empty string");

  let state = "created";
  let generation = 0;
  let mounted = false;
  let lastTask = null;
  const descriptor = deepFreeze({
    ...WORLD_ROOM, ...roomCopy, owner: SOPHIA_WORLD_OWNER,
    executionFloor: "Zachary's local floor", separate: true, connected: true,
  });
  // Workspace owns authorization, consent matching and audit/publish gates.
  workspace.registerCapability("service-workers", { invoke: task => workerAdapter.invoke(task) });

  function snapshot() {
    return deepFreeze({ owner: SOPHIA_WORLD_OWNER, state, generation, room: descriptor,
      workerCount, lastTask: lastTask ? { ...lastTask } : null });
  }
  async function enter() {
    if (state !== "created" && state !== "suspended") throw new Error("WORLD_INVALID_STATE");
    await workspace.activate();
    try {
      if (await localFloor.mount(descriptor) !== true) throw new Error("LOCAL_FLOOR_MOUNT_NOT_ACKNOWLEDGED");
      mounted = true; state = "active"; generation += 1;
      return snapshot();
    } catch (error) {
      // A failed/partial mount is compensated before the workspace is suspended.
      try { await localFloor.unmount(descriptor); } catch {}
      try { await workspace.suspend(); } catch {}
      throw error;
    }
  }
  async function runTask(task, grant) {
    if (state !== "active" || !mounted) throw new Error("WORLD_NOT_ACTIVE");
    const safeTask = cloneFrozen(task);
    const result = await workspace.invoke("service-workers", safeTask, grant);
    lastTask = deepFreeze({ id: typeof safeTask.id === "string" ? safeTask.id : null,
      completed: true, verdict: result && Number.isInteger(result.verdict) ? result.verdict : null });
    generation += 1;
    return deepFreeze({ owner: SOPHIA_WORLD_OWNER, task: lastTask, result });
  }
  async function projectDisplay() {
    const base = workspace.getPlatformDisplayProjection();
    const projection = deepFreeze({ kind: "sophia.world-display.v1", owner: SOPHIA_WORLD_OWNER,
      workspaceId: base.workspaceId, roomId: descriptor.id, label: "Sophia — connected local world",
      state, generation, interactive: false, executionEnabled: false, displayOnly: true });
    if (display && await display.render(projection) !== true) throw new Error("DISPLAY_PROJECTION_NOT_ACKNOWLEDGED");
    return projection;
  }
  async function leave() {
    if (state !== "active" || !mounted) throw new Error("WORLD_NOT_ACTIVE");
    if (await localFloor.unmount(descriptor) !== true) throw new Error("LOCAL_FLOOR_UNMOUNT_NOT_ACKNOWLEDGED");
    mounted = false; await workspace.suspend(); state = "suspended"; generation += 1;
    return snapshot();
  }
  async function close() {
    if (state === "closed") return snapshot();
    if (mounted) {
      if (await localFloor.unmount(descriptor) !== true) throw new Error("LOCAL_FLOOR_UNMOUNT_NOT_ACKNOWLEDGED");
      mounted = false;
    }
    await workspace.close(); state = "closed"; generation += 1;
    return snapshot();
  }
  return Object.freeze({ owner: SOPHIA_WORLD_OWNER, room: descriptor, workerCount, snapshot, enter, leave, runTask, projectDisplay, close });
}
