import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import {
  createSophiaEnvironment,
  SOPHIA_OWNER,
  ALLOW,
} from "../src/sophia/legion14-environment.mjs";

const require = createRequire(import.meta.url);
const { RoomEngine } = require("../src/room");
const THREE = require("three");

function buildComposition({ mountFails = false } = {}) {
  const calls = [];
  const projections = [];
  let engine = null;
  let mountCount = 0;

  const environment = createSophiaEnvironment({
    localFloor: {
      async openWorkspace(input) {
        calls.push(["openWorkspace", input]);
        return {
          workspaceId: input.workspaceId,
          roomId: "sophia-place",
          status: "open",
          journalCount: 0,
          artifactCount: 0,
          taskCount: 0,
        };
      },
      async closeWorkspace(input) {
        calls.push(["closeWorkspace", input]);
        return true;
      },
    },
    room: {
      async mount({ workspace, owner }) {
        mountCount += 1;
        calls.push(["mount", workspace.workspaceId, owner]);
        if (mountFails && mountCount === 1) throw new Error("renderer unavailable");
        engine = new RoomEngine({ width: 24, depth: 24, height: 8 });
        const avatar = new THREE.Group();
        avatar.name = "SophiaAvatar";
        engine.addActor("sophia", avatar, { radius: 0.35 });
        const displayMarker = new THREE.Group();
        displayMarker.name = "PlatformDisplayMarker";
        engine.addDisplay(displayMarker);
        engine.start();
        return { engine, avatar };
      },
      async unmount(handle) {
        calls.push(["unmount", handle.engine.scene.name]);
        handle.engine.stop();
        handle.engine.dispose();
        return true;
      },
    },
    orchestrator: {
      async dispatch(input) {
        calls.push(["dispatch", input]);
        return {
          verdict: ALLOW,
          dispatched: true,
          completed: true,
          workerCount: input.workers.length,
          maxWorkers: input.maxWorkers,
          orderedWorkerIds: input.workers.map((worker) => worker.id),
        };
      },
    },
    display: {
      async publish(projection) {
        projections.push(projection);
        return true;
      },
    },
    authorize: async ({ consentRef, capabilityRef }) => ({
      verdict: ALLOW,
      consentRef,
      capabilityRef,
    }),
    audit: {
      async acknowledge(input) {
        calls.push(["audit", input]);
        return true;
      },
    },
  });

  return { environment, calls, projections, getEngine: () => engine };
}

test("Legion 8 composes Sophia's real room with the local workspace and redacted display", async () => {
  const { environment, calls, projections, getEngine } = buildComposition();
  const projection = await environment.open({ workspaceId: "sophia-zdh-local" });
  const engine = getEngine();

  assert.equal(calls[0][0], "openWorkspace");
  assert.equal(calls[0][1].storageScope, "local-floor");
  assert.equal(calls[0][1].isolation, "separate");
  assert.equal(calls[0][1].owner, SOPHIA_OWNER);

  assert.equal(engine.scene.name, "SophiaRoom");
  assert.equal(engine.actorRoot.getObjectByName("SophiaAvatar").name, "SophiaAvatar");
  assert.equal(engine.displayRoot.getObjectByName("PlatformDisplayMarker").name, "PlatformDisplayMarker");
  assert.notEqual(engine.actorRoot, engine.displayRoot);
  assert.equal(engine.state.status, "running");

  assert.equal(projection.projectionOnly, true);
  assert.equal(projection.workspaceId, "sophia-zdh-local");
  assert.equal("journal" in projection, false);
  assert.equal("artifacts" in projection, false);
  assert.equal(Object.isFrozen(projection), true);

  const workers = Array.from({ length: 16 }, (_, i) => ({ id: `worker-${String(i + 1).padStart(2, "0")}` })).reverse();
  const result = await environment.dispatch({
    task: "room integration verification",
    workers,
    consentRef: "legion8-consent",
    capabilityRef: "legion8-worker-capability",
  });

  assert.equal(result.verdict, ALLOW);
  assert.equal(result.dispatched, true);
  assert.equal(result.result.workerCount, 16);
  assert.equal(result.result.maxWorkers, 16);
  assert.deepEqual(result.result.orderedWorkerIds, workers.map((x) => x.id).sort());
  assert.equal(calls.some(([name]) => name === "audit"), true);
  assert.equal(projections.length, 1);

  assert.equal(await environment.close(), true);
  assert.equal(engine.state.status, "disposed");
  assert.equal(calls.some(([name]) => name === "unmount"), true);
  assert.equal(calls.some(([name]) => name === "closeWorkspace"), true);
});

test("room-mount failure rolls back the local workspace without publishing a live display", async () => {
  const { environment, calls, projections } = buildComposition({ mountFails: true });
  await assert.rejects(
    environment.open({ workspaceId: "sophia-zdh-rollback" }),
    /renderer unavailable/,
  );
  assert.equal(calls.some(([name]) => name === "closeWorkspace"), true);
  assert.equal(projections.length, 0);
  await environment.open({ workspaceId: "sophia-zdh-rollback" });
  assert.equal(projections.length, 1);
  await environment.close();
});
