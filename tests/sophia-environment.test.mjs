import test from "node:test";
import assert from "node:assert/strict";
import { createSophiaEnvironment, SOPHIA_OWNER } from "../src/sophia-environment/environment.mjs";

const make = (overrides = {}) => createSophiaEnvironment({
  orchestrator: { workerCount: 16, run: async task => ({ verdict: 1, attempts: 1, taskId: task.id }) },
  authorize: async () => true,
  audit: async () => true,
  ...overrides,
});

test("creates a separate Sophia room with Zachary ownership and display-only platform projection", () => {
  const env = make();
  assert.equal(env.owner, SOPHIA_OWNER);
  assert.equal(env.manifest.room.name, "Sophia's Place");
  assert.equal(env.manifest.topology.localFloor, "Zachary's local floor");
  assert.equal(env.manifest.topology.platformProjection, "display-only-dummy");
  assert.equal(env.manifest.capabilities.outboundNetwork, false);
  assert.equal(env.manifest.capabilities.telemetry, false);
  assert.equal(env.manifest.capabilities.shell, false);
});

test("enforces a 16-worker maximum", () => {
  assert.throws(() => make({ orchestrator: { workerCount: 17, run: async () => ({}) } }), /1..16/);
  assert.throws(() => make({ orchestrator: { workerCount: 0, run: async () => ({}) } }), /1..16/);
});

test("requires explicit entry before dispatch and positive authorization plus durable audit", async () => {
  const env = make();
  await assert.rejects(env.runTask({ id: "early" }), /must be active/);
  env.enter();
  const denied = make({ authorize: async () => undefined });
  denied.enter();
  await assert.rejects(denied.runTask({ id: "denied" }), /authorization denied/);
  const unaudited = make({ audit: async () => false });
  unaudited.enter();
  await assert.rejects(unaudited.runTask({ id: "unaudited" }), /audit acknowledgement/);
});

test("dispatches only after authorization and audit and records the bounded result", async () => {
  const events = [];
  const env = make({
    authorize: async task => { events.push(["authorize", task.id]); return true; },
    audit: async record => { events.push(["audit", record.taskId]); return true; },
  });
  env.enter();
  const report = await env.runTask({ id: "work-1", operation: "analyze" });
  assert.deepEqual(events, [["authorize", "work-1"], ["audit", "work-1"]]);
  assert.equal(report.owner, SOPHIA_OWNER);
  assert.equal(report.task.verdict, 1);
  assert.equal(env.snapshot().lastTask.taskId, "work-1");
});

test("platform projection is display-only and never receives execution authority", async () => {
  let captured;
  const env = make({ platformDisplayAdapter: { render: async value => { captured = value; return true; } } });
  const projection = await env.projectDisplay();
  assert.equal(projection.displayOnly, true);
  assert.equal(captured.executionAuthority, "local-environment");
  assert.equal(captured.displayOnly, true);
});

test("refuses non-loopback bridge binding", () => {
  assert.throws(() => make({ bridgeHost: "0.0.0.0" }), /loopback/);
});

test("persistence requires positive acknowledgement", async () => {
  const env = make({ persistenceAdapter: { save: async () => true } });
  assert.equal(await env.save(), true);
  const failed = make({ persistenceAdapter: { save: async () => undefined } });
  await assert.rejects(failed.save(), /acknowledge/);
});

test("lifecycle is bounded, observable, and disposal is terminal", () => {
  const env = make();
  const states = [];
  env.subscribe(view => states.push(view.state));
  env.enter();
  env.pause();
  env.resume();
  assert.deepEqual(states, ["ready", "active", "paused", "active"]);
  assert.equal(env.dispose(), true);
  assert.equal(env.dispose(), false);
  assert.throws(() => env.enter(), /disposed/);
});
