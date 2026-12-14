import test from "node:test";
import assert from "node:assert/strict";
import { AutonomousLoop, AutonomousLoopError } from "../src/autonomous-loop/index.mjs";

const harness = (overrides = {}) => {
  const records = [];
  const calls = [];
  const loop = new AutonomousLoop({
    runIteration: async context => { calls.push(context); return { ok: true }; },
    authorize: async () => true,
    audit: async record => { records.push(record); return true; },
    ...overrides
  });
  return { loop, records, calls };
};

test("runs only the configured number of iterations and audits lifecycle", async () => {
  const { loop, records, calls } = harness({ maxIterations: 3 });
  const report = await loop.start();
  assert.equal(report.state, "completed");
  assert.equal(report.iterations.length, 3);
  assert.equal(calls.length, 3);
  assert.equal(new Set(calls.map(x => x.idempotencyKey)).size, 3);
  assert.ok(records.some(x => x.type === "loop.started"));
  assert.ok(records.some(x => x.type === "loop.finished"));
});

test("authorization is default-deny and denied work never executes", async () => {
  const { loop, records, calls } = harness({ authorize: async () => undefined });
  const report = await loop.start();
  assert.equal(report.state, "failed");
  assert.equal(report.error.code, "AUTHORIZATION_DENIED");
  assert.equal(calls.length, 0);
  assert.ok(records.some(x => x.type === "loop.failed"));
});

test("audit failure before execution fails closed", async () => {
  let calls = 0;
  const loop = new AutonomousLoop({
    runIteration: async () => { calls++; },
    authorize: async () => true,
    audit: async () => { throw new Error("ledger unavailable"); }
  });
  const report = await loop.start();
  assert.equal(report.state, "failed");
  assert.equal(report.error.message, "ledger unavailable");
  assert.equal(calls, 0);
});

test("audit adapter must positively acknowledge durable append", async () => {
  let calls = 0;
  const loop = new AutonomousLoop({
    runIteration: async () => { calls++; },
    authorize: async () => true,
    audit: async () => undefined
  });
  const report = await loop.start();
  assert.equal(report.state, "failed");
  assert.equal(report.error.code, "AUDIT_REJECTED");
  assert.equal(calls, 0);
});

test("iteration timeout aborts its signal and fails the loop", async () => {
  let observedAbort = false;
  const { loop } = harness({
    iterationTimeoutMs: 15,
    runIteration: ({ signal }) => new Promise((resolve, reject) => {
      signal.addEventListener("abort", () => { observedAbort = true; reject(signal.reason); }, { once: true });
    })
  });
  const report = await loop.start();
  assert.equal(report.state, "failed");
  assert.equal(report.error.code, "ITERATION_TIMEOUT");
  assert.equal(observedAbort, true);
});

test("operator stop interrupts a non-cooperative worker wait", async () => {
  const { loop } = harness({ runIteration: () => new Promise(() => {}) });
  const running = loop.start();
  await new Promise(resolve => setTimeout(resolve, 5));
  const report = await loop.stop("operator requested halt");
  assert.equal(report.state, "stopped");
  assert.equal(report.reason, "operator requested halt");
  assert.equal((await running).state, "stopped");
});

test("retry is opt-in and preserves one idempotency key across attempts", async () => {
  const keys = [];
  let attempts = 0;
  const { loop, records } = harness({
    maxIterations: 1,
    maxRetries: 1,
    retryable: error => error.code === "TEMPORARY",
    runIteration: async context => {
      keys.push(context.idempotencyKey);
      attempts++;
      if (attempts === 1) throw new AutonomousLoopError("TEMPORARY", "retry me");
      return "ok";
    }
  });
  const report = await loop.start();
  assert.equal(report.state, "completed");
  assert.deepEqual(keys, [keys[0], keys[0]]);
  assert.ok(records.some(x => x.type === "loop.iteration.retrying"));
  assert.equal(report.iterations[0].attempts, 2);
});

test("continuation policy can stop before starting another iteration", async () => {
  const { loop, calls } = harness({ maxIterations: 4, continueWhen: ({ iteration }) => iteration < 2 });
  const report = await loop.start();
  assert.equal(report.state, "stopped");
  assert.equal(report.reason, "continuation_policy_stopped");
  assert.equal(calls.length, 1);
});

test("runtime budget bounds total work independently of iteration count", async () => {
  let now = 1000;
  let calls = 0;
  const { loop } = harness({
    maxIterations: 10,
    maxRuntimeMs: 5,
    iterationTimeoutMs: 100,
    clock: () => now,
    runIteration: async () => { calls++; now += 5; return true; }
  });
  const report = await loop.start();
  assert.equal(report.state, "stopped");
  assert.equal(report.reason, "runtime_budget_exhausted");
  assert.equal(calls, 1);
});

test("loop instance cannot be restarted", async () => {
  const { loop } = harness();
  await loop.start();
  assert.throws(() => loop.start(), { code: "ALREADY_STARTED" });
});

test("configuration rejects unbounded or invalid budgets", () => {
  assert.throws(() => harness({ maxIterations: 0 }), /maxIterations/);
  assert.throws(() => harness({ maxRetries: -1 }), /maxRetries/);
  assert.throws(() => harness({ iterationTimeoutMs: 0 }), /iterationTimeoutMs/);
});
