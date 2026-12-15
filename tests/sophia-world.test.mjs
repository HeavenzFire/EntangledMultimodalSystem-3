import test from "node:test";
import assert from "node:assert/strict";
import { createSophiaWorld, SOPHIA_WORLD_OWNER } from "../src/sophia-workspace/world.mjs";
function fixture(overrides = {}) {
  const calls = [];
  const workspace = {
    activate: async () => calls.push("activate"), suspend: async () => calls.push("suspend"),
    close: async () => calls.push("close"),
    registerCapability: (name, adapter) => { calls.push(["register", name]); workspace.capability = adapter; },
    invoke: async (name, task, grant) => {
      calls.push(["invoke", name, grant?.consentRef]);
      if (name !== "service-workers" || grant?.consentRef !== "consent-1") throw new Error("DENIED");
      return workspace.capability.invoke(task);
    },
    getPlatformDisplayProjection: () => ({ workspaceId: "sophia-ws", roomId: "sophia-room" }),
  };
  const localFloor = { mount: async room => { calls.push(["mount", room.id]); return true; },
    unmount: async room => { calls.push(["unmount", room.id]); return true; } };
  const workerAdapter = { invoke: async task => ({ verdict: 1, taskId: task.id }) };
  const world = createSophiaWorld({ workspace, localFloor, workerAdapter, workerCount: 16, ...overrides });
  return { world, workspace, calls };
}
test("creates independently owned room on Zachary's local floor", () => {
  const { world } = fixture();
  assert.equal(world.owner, SOPHIA_WORLD_OWNER);
  assert.equal(world.room.name, "Sophia's Place");
  assert.equal(world.room.executionFloor, "Zachary's local floor");
  assert.equal(world.room.separate, true); assert.equal(world.room.connected, true);
});
test("enforces 1..16 workers", () => {
  const { workspace } = fixture();
  assert.throws(() => createSophiaWorld({ workspace, localFloor: { mount() {}, unmount() {} },
    workerAdapter: { invoke() {} }, workerCount: 17 }), /1..16/);
});
test("mount acknowledgement is required and failed mount is compensated", async () => {
  const { world, calls } = fixture({ localFloor: {
    mount: async () => false, unmount: async () => { calls.push("compensating-unmount"); return true; },
  } });
  await assert.rejects(world.enter(), /MOUNT_NOT_ACKNOWLEDGED/);
  assert.ok(calls.includes("suspend")); assert.ok(calls.includes("compensating-unmount"));
  assert.equal(world.snapshot().state, "created");
});
test("enters and leaves local world through explicit adapters", async () => {
  const { world, calls } = fixture();
  assert.equal((await world.enter()).state, "active");
  assert.equal((await world.leave()).state, "suspended");
  assert.ok(calls.some(x => Array.isArray(x) && x[0] === "mount"));
  assert.ok(calls.some(x => Array.isArray(x) && x[0] === "unmount"));
});
test("blocks task dispatch until world is entered", async () => {
  const { world } = fixture();
  await assert.rejects(world.runTask({ id: "early" }, { consentRef: "consent-1" }), /WORLD_NOT_ACTIVE/);
});
test("routes task through workspace authorization and service adapter", async () => {
  const { world, calls } = fixture(); await world.enter();
  const result = await world.runTask({ id: "task-1", operation: "analyze" },
    { consentRef: "consent-1", capabilityRef: "workers-1" });
  assert.equal(result.owner, SOPHIA_WORLD_OWNER); assert.equal(result.task.verdict, 1);
  assert.ok(calls.some(x => Array.isArray(x) && x[0] === "invoke"));
});
test("clones and freezes task input before handing it to a worker", async () => {
  let observed;
  const { world } = fixture({ workerAdapter: { invoke: async task => {
    observed = task; return { verdict: 1 };
  } } });
  await world.enter();
  const original = { id: "immutable-1", options: { mode: "safe" } };
  await world.runTask(original, { consentRef: "consent-1", capabilityRef: "workers-1" });
  original.options.mode = "mutated";
  assert.equal(observed.options.mode, "safe");
  assert.equal(Object.isFrozen(observed), true);
  assert.equal(Object.isFrozen(observed.options), true);
});
test("platform projection is strictly display-only", async () => {
  let received;
  const { world } = fixture({ display: { render: async p => { received = p; return true; } } });
  const p = await world.projectDisplay();
  assert.equal(p.interactive, false); assert.equal(p.executionEnabled, false);
  assert.equal(p.displayOnly, true); assert.equal(received.kind, "sophia.world-display.v1");
});
test("display acknowledgement failure is surfaced", async () => {
  const { world } = fixture({ display: { render: async () => false } });
  await assert.rejects(world.projectDisplay(), /DISPLAY_PROJECTION_NOT_ACKNOWLEDGED/);
});
test("close unmounts and closes workspace; repeated close is safe", async () => {
  const { world, calls } = fixture(); await world.enter();
  assert.equal((await world.close()).state, "closed");
  assert.equal((await world.close()).state, "closed"); assert.ok(calls.includes("close"));
});
