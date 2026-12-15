import test from "node:test";
import assert from "node:assert/strict";
import {
  createSophiaGPTLocalBridge,
  SOPHIA_BRIDGE_OWNER,
  SOPHIA_BRIDGE_MAX_WORKERS,
  ALLOW,
  ABSTAIN,
  DENY
} from "../src/sophia-workspace/gpt-local-bridge.mjs";

function fixture(overrides = {}) {
  const calls = [];
  const gptStatuses = [];
  const displayProjections = [];
  const worldState = { active: false, room: { id: "sophia-place" } };
  const world = {
    snapshot() { return { state: worldState.active ? "active" : "closed", room: worldState.room }; },
    async enter() { calls.push("world.enter"); worldState.active = true; return this.snapshot(); },
    async runTask(task, grant) {
      calls.push(["world.runTask", task, grant]);
      assert.equal(worldState.active, true);
      return { completed: true, taskId: task.id };
    },
    async projectDisplay() {
      return { displayOnly: true, executionEnabled: false, roomId: "sophia-place", state: "active" };
    },
    async close() { calls.push("world.close"); worldState.active = false; }
  };
  const localBridge = {
    async attach(input) { calls.push(["attach", input]); return true; },
    async detach() { calls.push("detach"); return true; },
    async deliverTask(envelope) { calls.push(["deliverTask", envelope]); return true; }
  };
  const adapters = {
    world,
    localBridge,
    gptSurface: { async publishStatus(value) { gptStatuses.push(value); } },
    display: { async publish(value) { displayProjections.push(value); } },
    authorize: async ({ consentRef, capabilityRef }) => ({
      verdict: ALLOW, consentRef, capabilityRef
    }),
    audit: { async acknowledge() { return true; } },
    ...overrides
  };
  return {
    bridge: createSophiaGPTLocalBridge(adapters),
    calls, gptStatuses, displayProjections, worldState
  };
}

test("opens Sophia's local world and attaches only the explicit GPT bridge", async () => {
  const { bridge, calls, gptStatuses, displayProjections, worldState } = fixture();
  const status = await bridge.openWorld();
  assert.equal(status.owner, SOPHIA_BRIDGE_OWNER);
  assert.equal(status.world, "active");
  assert.equal(status.chat, "attached");
  assert.equal(worldState.active, true);
  const attach = calls.find(x => Array.isArray(x) && x[0] === "attach")[1];
  assert.deepEqual(attach.capabilities, ["status", "task-handoff"]);
  assert.equal(attach.maxWorkers, 16);
  assert.equal(gptStatuses.length, 1);
  assert.equal(displayProjections.length, 1);
  assert.equal(displayProjections[0].displayOnly, true);
  assert.equal(displayProjections[0].executionEnabled, false);
});

test("disconnecting GPT leaves the local world active and does not stop it", async () => {
  const { bridge, calls, worldState } = fixture();
  await bridge.openWorld();
  const status = await bridge.disconnectChat();
  assert.equal(status.chat, "detached");
  assert.equal(status.world, "active");
  assert.equal(worldState.active, true);
  assert.equal(calls.includes("world.close"), false);
  assert.equal(calls.includes("world.leave"), false);
  await assert.rejects(
    bridge.submitFromGPT({ task: { action: "x" }, taskId: "t1", workers: [{ id: "w1" }],
      consentRef: "c1", capabilityRef: "p1" }),
    /GPT_BRIDGE_NOT_ATTACHED/
  );
});

test("reconnects GPT without reopening the local world", async () => {
  const { bridge, calls, worldState } = fixture();
  await bridge.openWorld();
  await bridge.disconnectChat();
  const before = calls.filter(x => x === "world.enter").length;
  const status = await bridge.reconnectChat();
  assert.equal(status.chat, "attached");
  assert.equal(status.world, "active");
  assert.equal(calls.filter(x => x === "world.enter").length, before);
  assert.equal(worldState.active, true);
});

test("task handoff requires exact ALLOW, matching grant references, and audit acknowledgement", async () => {
  for (const verdict of [DENY, ABSTAIN, 99]) {
    const { bridge, calls } = fixture({
      authorize: async ({ consentRef, capabilityRef }) => ({ verdict, consentRef, capabilityRef })
    });
    await bridge.openWorld();
    const result = await bridge.submitFromGPT({
      task: { action: "inspect" }, taskId: "task-1", workers: [{ id: "w1" }],
      consentRef: "consent-1", capabilityRef: "cap-1"
    });
    assert.equal(result.accepted, false);
    assert.equal(calls.some(x => Array.isArray(x) && x[0] === "world.runTask"), false);
  }
  const mismatch = fixture({
    authorize: async () => ({ verdict: ALLOW, consentRef: "wrong", capabilityRef: "cap-1" })
  });
  await mismatch.bridge.openWorld();
  const denied = await mismatch.bridge.submitFromGPT({
    task: { action: "inspect" }, taskId: "task-2", workers: [{ id: "w1" }],
    consentRef: "consent-1", capabilityRef: "cap-1"
  });
  assert.equal(denied.verdict, ABSTAIN);
  assert.equal(denied.accepted, false);

  const noAudit = fixture({ audit: { async acknowledge() { return false; } } });
  await noAudit.bridge.openWorld();
  const pending = await noAudit.bridge.submitFromGPT({
    task: { action: "inspect" }, taskId: "task-3", workers: [{ id: "w1" }],
    consentRef: "consent-1", capabilityRef: "cap-1"
  });
  assert.equal(pending.verdict, ABSTAIN);
  assert.equal(pending.reason, "audit-not-acknowledged");
});

test("accepted tasks use stable IDs, sorted unique workers, and a local-only handoff envelope", async () => {
  const { bridge, calls } = fixture();
  await bridge.openWorld();
  const result = await bridge.submitFromGPT({
    task: { action: "run-checks", input: "non-secret task data" },
    taskId: "legion19-check-1",
    workers: [{ id: "worker-b" }, { id: "worker-a" }],
    consentRef: "consent-1",
    capabilityRef: "capability-1"
  });
  assert.equal(result.verdict, ALLOW);
  assert.equal(result.accepted, true);
  const envelope = calls.find(x => Array.isArray(x) && x[0] === "deliverTask")[1];
  assert.equal(envelope.schema, "heavenzfire.packet.v1");
  assert.equal(envelope.executionFloor, "Zachary's local floor");
  assert.deepEqual(envelope.workers.map(x => x.id), ["worker-a", "worker-b"]);
  assert.equal(calls.some(x => Array.isArray(x) && x[0] === "world.runTask"), true);
});

test("rejects over-limit or duplicate workers and malformed task identifiers", async () => {
  const { bridge, calls } = fixture();
  await bridge.openWorld();
  await assert.rejects(bridge.submitFromGPT({
    task: { action: "x" }, taskId: "bad/../id",
    workers: [{ id: "w1" }], consentRef: "c", capabilityRef: "p"
  }), /taskId/);
  await assert.rejects(bridge.submitFromGPT({
    task: { action: "x" }, taskId: "task-4",
    workers: Array.from({ length: SOPHIA_BRIDGE_MAX_WORKERS + 1 }, (_, i) => ({ id: "w" + i })),
    consentRef: "c", capabilityRef: "p"
  }), /1\.\.16/);
  await assert.rejects(bridge.submitFromGPT({
    task: { action: "x" }, taskId: "task-5",
    workers: [{ id: "same" }, { id: "same" }], consentRef: "c", capabilityRef: "p"
  }), /unique/);
  assert.equal(calls.some(x => Array.isArray(x) && x[0] === "world.runTask"), false);
});

test("close is explicit and closes the local world only when requested", async () => {
  const { bridge, calls, worldState } = fixture();
  await bridge.openWorld();
  await bridge.disconnectChat();
  assert.equal(worldState.active, true);
  const closed = await bridge.closeWorld();
  assert.equal(closed.world, "closed");
  assert.equal(closed.chat, "detached");
  assert.equal(worldState.active, false);
  assert.equal(calls.filter(x => x === "world.close").length, 1);
});
