import test from "node:test";
import assert from "node:assert/strict";
import {
  createSophiaWorld,
  LEGION21_OWNER,
  LEGION21_WORLD_ID,
  LEGION21_WORKSPACE_ID
} from "../src/sophia/legion21-world.mjs";

function fixture(overrides = {}) {
  const calls = [];
  const projections = [];
  let environmentOpens = 0;
  let roomMounts = 0;
  const adapters = {
    environment: {
      async open(input) {
        environmentOpens += 1;
        calls.push(["open", input]);
        return { workspaceId: input.workspaceId };
      },
      async dispatch(input) {
        calls.push(["dispatch", input]);
        return { verdict: 1, dispatched: true };
      },
      async refreshDisplay() { calls.push(["refreshDisplay"]); return true; }
    },
    localFloor: {
      async attachWorld(world) { calls.push(["attach", world.id]); return true; },
      async detachWorld(world) { calls.push(["detach", world.id]); return true; }
    },
    room: {
      async mount(input) {
        roomMounts += 1;
        calls.push(["mount", input.workspaceId]);
        return { room: input.world.room.id, generation: roomMounts };
      },
      async unmount(handle) { calls.push(["unmount", handle.room]); return true; }
    },
    display: {
      async publish(projection) { projections.push(projection); return true; }
    },
    ...overrides
  };
  const world = createSophiaWorld(adapters);
  return { world, calls, projections, adapters, getOpens: () => environmentOpens };
}

test("enters Sophia's own room and persistent local workspace", async () => {
  const f = fixture();
  const state = await f.world.enter();
  assert.equal(state.state, "active");
  assert.equal(state.workspaceId, LEGION21_WORKSPACE_ID);
  assert.equal(f.world.world.id, LEGION21_WORLD_ID);
  assert.equal(f.world.world.owner, LEGION21_OWNER);
  assert.equal(f.world.world.executionFloor, "Zachary's local floor");
  assert.equal(f.world.world.separate, true);
  assert.equal(f.world.world.connected, true);
});

test("platform receives only inert display projection", async () => {
  const f = fixture();
  await f.world.enter();
  const projection = f.projections.at(-1);
  assert.equal(projection.displayOnly, true);
  assert.equal(projection.interactive, false);
  assert.equal(projection.executionEnabled, false);
  assert.equal("task" in projection, false);
  assert.equal("journal" in projection, false);
  assert.equal("artifacts" in projection, false);
  assert.equal(Object.isFrozen(projection), true);
});

test("leave and re-enter reuse workspace without deleting it", async () => {
  const f = fixture();
  await f.world.enter();
  const left = await f.world.leave();
  assert.equal(left.state, "suspended");
  assert.equal(left.persistentWorkspacePreserved, true);
  const entered = await f.world.enter();
  assert.equal(entered.state, "active");
  assert.equal(f.getOpens(), 1);
  assert.equal(f.calls.filter(([name]) => name === "attach").length, 2);
  assert.equal(f.calls.filter(([name]) => name === "detach").length, 1);
});

test("delegates tasks to sibling authorization and worker orchestration", async () => {
  const f = fixture();
  await f.world.enter();
  const workers = Array.from({length:16}, (_, i) => ({id:"mini-"+String(i+1)}));
  const result = await f.world.runTask({
    task: "validate a workspace artifact",
    workers,
    consentRef: "consent:example",
    capabilityRef: "capability:example"
  });
  assert.equal(result.dispatched, true);
  assert.equal(f.calls.filter(([name]) => name === "dispatch").length, 1);
});

test("rejects worker rosters above 16 before dispatch", async () => {
  const f = fixture();
  await f.world.enter();
  const workers = Array.from({length:17}, (_, i) => ({id:"mini-"+i}));
  await assert.rejects(
    f.world.runTask({task:"x", workers, consentRef:"c", capabilityRef:"p"}),
    /1\.\.16/
  );
  assert.equal(f.calls.filter(([name]) => name === "dispatch").length, 0);
});

test("does not dispatch work while the world is outside the room", async () => {
  const f = fixture();
  await f.world.enter();
  await f.world.leave();
  await assert.rejects(
    f.world.runTask({task:"x", workers:[{id:"mini-1"}], consentRef:"c", capabilityRef:"p"}),
    /WORLD_NOT_ACTIVE/
  );
});

test("compensates a failed room mount without destroying the workspace", async () => {
  let mounts = 0;
  const f = fixture({
    room: {
      async mount() { mounts += 1; if (mounts === 1) throw new Error("room unavailable"); return {ok:true}; },
      async unmount() { return true; }
    }
  });
  await assert.rejects(f.world.enter(), /room unavailable/);
  assert.equal(f.world.snapshot().state, "suspended");
  assert.equal(f.world.snapshot().persistentWorkspacePreserved, true);
  assert.equal(f.calls.some(([name]) => name === "detach"), true);
  assert.equal(f.getOpens(), 1);
  await f.world.enter();
  assert.equal(f.world.snapshot().state, "active");
  assert.equal(f.getOpens(), 1);
});

test("fails closed if the display projection is not acknowledged", async () => {
  const f = fixture({
    display: { async publish() { return false; } }
  });
  await assert.rejects(f.world.enter(), /DISPLAY_PROJECTION_NOT_ACKNOWLEDGED/);
  assert.equal(f.world.snapshot().state, "suspended");
});

test("rejects a world descriptor outside Zachary's local-floor boundary", () => {
  const f = fixture();
  assert.throws(() => createSophiaWorld({
    ...f.adapters,
    world: {
      ...f.world.world,
      executionFloor: "cloud",
      workspace: { ...f.world.world.workspace, storageScope: "cloud" }
    }
  }), /ownership boundary/);
});

test("never exposes destructive close/delete operations", () => {
  const f = fixture();
  assert.equal("close" in f.world, false);
  assert.equal("delete" in f.world, false);
  assert.equal("destroy" in f.world, false);
});


test("marks the world degraded when detach acknowledgement is missing", async () => {
  const f = fixture({ localFloor: {
    async attachWorld() { return true; },
    async detachWorld() { return false; }
  } });
  await f.world.enter();
  await assert.rejects(f.world.leave(), /LOCAL_FLOOR_DETACH_NOT_ACKNOWLEDGED/);
  assert.equal(f.world.snapshot().state, "degraded");
  await assert.rejects(f.world.runTask({ task: "blocked", workers: [{ id: "mini-1" }] }), /WORLD_NOT_ACTIVE/);
});

test("marks the world degraded when mount rollback cannot unmount the partial room", async () => {
  const f = fixture({
    room: {
      async mount() { throw new Error("room unavailable"); },
      async unmount() { return true; }
    },
    localFloor: {
      async attachWorld() { return true; },
      async detachWorld() { return false; }
    }
  });
  await assert.rejects(f.world.enter(), /WORLD_ENTRY_FAILED_AND_ROLLBACK_INCOMPLETE/);
  assert.equal(f.world.snapshot().state, "degraded");
});


test("marks the world degraded when leave cannot publish the suspended projection", async () => {
  let publishes = 0;
  const f = fixture({
    display: {
      async publish() {
        publishes += 1;
        return publishes === 1;
      }
    }
  });
  await f.world.enter();
  await assert.rejects(
    f.world.leave(),
    /WORLD_LEAVE_DISPLAY_PUBLICATION_FAILED/
  );
  assert.equal(f.world.snapshot().state, "degraded");
  assert.equal(f.world.snapshot().attached, false);
  await assert.rejects(
    f.world.runTask({ task: "blocked", workers: [{ id: "mini-1" }] }),
    /WORLD_NOT_ACTIVE/
  );
});
