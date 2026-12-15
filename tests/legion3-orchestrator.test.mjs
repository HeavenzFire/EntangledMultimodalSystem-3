import test from "node:test";
import assert from "node:assert/strict";
import { createLegion3Orchestrator, LEGION3_OWNER, VOTES } from "../src/legion3/orchestrator.mjs";

const workers = Array.from({ length: 16 }, (_, i) => ({
  id: `worker-${String(i + 1).padStart(2, "0")}`,
  async run(task, context) {
    assert.equal(context.owner, LEGION3_OWNER);
    return { copied: true, taskId: task.id, stage: context.stage, attempt: context.attempt };
  },
}));

test("caps roster at sixteen and rejects duplicate identities", () => {
  assert.throws(() => createLegion3Orchestrator({ workers: [...workers, { id: "extra", run() {} }], qualityGates: [() => true] }), /1..16/);
  assert.throws(() => createLegion3Orchestrator({ workers: [{ id: "x", run() {} }, { id: "x", run() {} }], qualityGates: [() => true] }), /duplicate/);
});

test("runs a 16-worker batch with deterministic evidence and two-person consensus", async () => {
  const orchestrator = createLegion3Orchestrator({
    workers,
    qualityGates: [(task, results) => task.id === "task-a" && results.test.length === 16],
    reviewers: [
      { id: "reviewer-a", review: () => VOTES.ACCEPT },
      { id: "reviewer-b", review: () => VOTES.ACCEPT },
    ],
  });
  const result = await orchestrator.run({ id: "task-a" });
  assert.equal(result.owner, "Zachary Dakota Hulse");
  assert.equal(result.workerResults.copy.length, 16);
  assert.equal(result.workerResults.test.length, 16);
  assert.deepEqual(result.stages, ["copy", "test"]);
  assert.equal(result.verdict, VOTES.ACCEPT);
  assert.ok(result.workerResults.copy.every((entry) => entry.result.stage === "copy"));
  assert.ok(result.workerResults.test.every((entry) => entry.result.stage === "test"));
});

test("failed quality gate rejects even if reviewers accept", async () => {
  const orchestrator = createLegion3Orchestrator({
    workers: workers.slice(0, 2),
    qualityGates: [() => false],
    reviewers: [
      { id: "a", review: () => VOTES.ACCEPT },
      { id: "b", review: () => VOTES.ACCEPT },
    ],
  });
  const result = await orchestrator.run({ id: "blocked" });
  assert.equal(result.verdict, VOTES.REJECT);
  assert.equal(result.attempts, 2);
  assert.equal(result.stage, "repeat");
  assert.equal(result.stages[0], "repeat");
});

test("one accept and abstention cannot produce consensus", async () => {
  const orchestrator = createLegion3Orchestrator({
    workers: workers.slice(0, 1),
    qualityGates: [() => true],
    reviewers: [
      { id: "a", review: () => VOTES.ACCEPT },
      { id: "b", review: () => VOTES.ABSTAIN },
    ],
  });
  assert.equal((await orchestrator.run({ id: "uncertain" })).verdict, VOTES.ABSTAIN);
});

test("explicit reject dominates accepts", async () => {
  const orchestrator = createLegion3Orchestrator({
    workers: workers.slice(0, 1),
    qualityGates: [() => true],
    reviewers: [
      { id: "a", review: () => VOTES.ACCEPT },
      { id: "b", review: () => VOTES.ACCEPT },
      { id: "c", review: () => VOTES.REJECT },
    ],
  });
  assert.equal((await orchestrator.run({ id: "rejected" })).verdict, VOTES.REJECT);
});

test("rejects malformed configuration and honors pre-aborted work", async () => {
  assert.throws(() => createLegion3Orchestrator({ workers, maxConcurrency: 17 }), /maxConcurrency/);
  assert.throws(() => createLegion3Orchestrator({ workers }), /at least one quality gate/);
  const controller = new AbortController();
  controller.abort();
  const orchestrator = createLegion3Orchestrator({ workers: workers.slice(0, 1), qualityGates: [() => true] });
  await assert.rejects(orchestrator.run({ id: "cancelled" }, { signal: controller.signal }), /aborted/);
});


test("runBatch preserves task order and does not overlap task lifecycles", async () => {
  const sequence = [];
  const orchestrator = createLegion3Orchestrator({
    workers: [{ id: "worker-a", async run(task, context) {
      sequence.push(task.id + ":" + context.stage);
      await new Promise((resolve) => setTimeout(resolve, 2));
      return { taskId: task.id, stage: context.stage };
    } }],
    maxConcurrency: 1,
    qualityGates: [() => true],
    reviewers: [
      { id: "reviewer-a", review: () => VOTES.ACCEPT },
      { id: "reviewer-b", review: () => VOTES.ACCEPT }
    ]
  });
  const results = await orchestrator.runBatch([{ id: "first" }, { id: "second" }]);
  assert.deepEqual(sequence, ["first:copy", "first:test", "second:copy", "second:test"]);
  assert.deepEqual(results.map((result) => result.taskId), ["first", "second"]);
});


test("deep-copies and freezes nested task data before worker dispatch", async () => {
  const source = { id: "nested", payload: { items: [1, { value: "original" }] } };
  let received;
  const orchestrator = createLegion3Orchestrator({
    workers: [{
      id: "worker-a",
      async run(task) { received = task; return { accepted: true }; }
    }],
    qualityGates: [() => true],
    reviewers: [
      { id: "reviewer-a", review: () => VOTES.ACCEPT },
      { id: "reviewer-b", review: () => VOTES.ACCEPT }
    ]
  });

  const result = await orchestrator.run(source);
  source.payload.items[1].value = "mutated";
  source.payload.items.push(3);

  assert.equal(result.verdict, VOTES.ACCEPT);
  assert.equal(received.payload.items[1].value, "original");
  assert.equal(received.payload.items.length, 2);
  assert.equal(Object.isFrozen(received), true);
  assert.equal(Object.isFrozen(received.payload), true);
  assert.equal(Object.isFrozen(received.payload.items), true);
  assert.equal(Object.isFrozen(received.payload.items[1]), true);
});

test("rejects cyclic, accessor, and non-plain task values", async () => {
  const orchestrator = createLegion3Orchestrator({
    workers: [{ id: "worker-a", run: async () => true }],
    qualityGates: [() => true]
  });
  const cyclic = {};
  cyclic.self = cyclic;
  await assert.rejects(orchestrator.run(cyclic), /cycles/);
  await assert.rejects(orchestrator.run({ date: new Date() }), /plain objects and arrays/);
  const accessor = {};
  Object.defineProperty(accessor, "value", { enumerable: true, get() { return 1; } });
  await assert.rejects(orchestrator.run(accessor), /accessor properties/);
});


test("preserves __proto__ as data without changing the task snapshot prototype", async () => {
  const source = JSON.parse('{"id":"prototype-safe","__proto__":{"polluted":true}}');
  let received;
  const orchestrator = createLegion3Orchestrator({
    workers: [{
      id: "worker-a",
      async run(task) { received = task; return true; }
    }],
    qualityGates: [() => true],
    reviewers: [
      { id: "reviewer-a", review: () => VOTES.ACCEPT },
      { id: "reviewer-b", review: () => VOTES.ACCEPT }
    ]
  });
  await orchestrator.run(source);
  assert.equal(Object.getPrototypeOf(received), Object.prototype);
  assert.equal(Object.hasOwn(received, "__proto__"), true);
  assert.equal(received["__proto__"].polluted, true);
  assert.equal(Object.isFrozen(received["__proto__"]), true);
});
