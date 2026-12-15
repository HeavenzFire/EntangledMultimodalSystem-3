import test from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createLocalFloorStore } from "../src/sophia-environment/local-floor-store.mjs";
import { createSophiaEnvironment, createSophiaWorkerRoster } from "../src/sophia-environment/index.mjs";

async function fixture(t) {
  const rootDir = await mkdtemp(join(tmpdir(), "sophia-floor-"));
  t.after(() => rm(rootDir, { recursive: true, force: true }));
  const room = { addDisplay() {}, addActor() {} };
  const localFloor = createLocalFloorStore({ rootDir });
  const projections = [];
  const displayProjection = (projection) => projections.push(projection);
  return { rootDir, room, localFloor, projections, displayProjection };
}

test("worker roster is deterministic, unique, and capped at sixteen", () => {
  const worker = (id) => ({ id, run: async () => true });
  assert.deepEqual(createSophiaWorkerRoster([worker("z"), worker("a")]).map((w) => w.id), ["a", "z"]);
  assert.throws(() => createSophiaWorkerRoster(Array.from({ length: 17 }, (_, i) => worker(`w${i}`))), /0..16/);
  assert.throws(() => createSophiaWorkerRoster([worker("same"), worker("same")]), /duplicate/);
});

test("environment opens a separate persistent local workspace and emits a read-only projection", async (t) => {
  const f = await fixture(t);
  const env = createSophiaEnvironment({ ...f, environmentId: "sophia-test-room" });
  const opened = await env.open();
  assert.equal(opened.owner, "Zachary Dakota Hulse");
  assert.equal(opened.subject, "Sophia");
  assert.equal(opened.workspace.title, "Sophia's Room");
  assert.equal(env.room, f.room);
  assert.equal(env.status, "open");
  assert.equal(f.projections.at(-1).writable, false);
  assert.equal(f.projections.at(-1).location, "Zachary's local floor");
  assert.equal(f.projections.at(-1).journal_count, 0);
  assert.equal(JSON.stringify(f.projections.at(-1)).includes("journal"), true);
  assert.equal((await f.localFloor.read()).environment_id, "sophia-test-room");
});

test("journal and artifacts persist atomically and survive a new environment instance", async (t) => {
  const f = await fixture(t);
  const first = createSophiaEnvironment({ ...f, environmentId: "sophia-test-room" });
  await first.open();
  await Promise.all([
    first.appendJournalEntry({ id: "entry-a", text: "Local work" }),
    first.appendJournalEntry({ id: "entry-b", text: "Independent workspace" }),
    first.addArtifact({ id: "artifact-a", kind: "note", path: "notes/one.md" }),
  ]);
  await first.close();

  const second = createSophiaEnvironment({ ...f, environmentId: "sophia-test-room" });
  const restored = await second.open();
  assert.deepEqual(restored.workspace.journal.map((x) => x.id).sort(), ["entry-a", "entry-b"]);
  assert.equal(restored.workspace.artifacts[0].id, "artifact-a");
  assert.equal(restored.revision, 5);
  const raw = await readFile(f.localFloor.filePath, "utf8");
  assert.equal(JSON.parse(raw).owner, "Zachary Dakota Hulse");
});

test("display projection omits journal contents and remains read-only", async (t) => {
  const f = await fixture(t);
  const env = createSophiaEnvironment({ ...f, environmentId: "sophia-test-room" });
  await env.open();
  await env.appendJournalEntry({ id: "private-note", text: "not projected" });
  const projection = env.getDisplayProjection();
  assert.equal(projection.journal_count, 1);
  assert.equal(JSON.stringify(projection).includes("not projected"), false);
  assert.equal(projection.writable, false);
  assert.equal(Object.isFrozen(projection), true);
});

test("task execution requires explicit conductor and Legion 3 adapters", async (t) => {
  const f = await fixture(t);
  const env = createSophiaEnvironment({ ...f, environmentId: "sophia-test-room" });
  await env.open();
  await assert.rejects(env.runTask({ id: "task-a" }), /conductor adapter is not configured/);
  await env.close();

  const f2 = await fixture(t);
  const workers = [{ id: "worker-01", run: async () => ({ ok: true }) }];
  const orchestrator = { run: async (task) => ({ taskId: task.id, attempts: 1, verdict: 1 }) };
  const conductor = { conduct: async (task) => ({ route: "host-controlled", taskId: task.id }) };
  const connected = createSophiaEnvironment({
    ...f2, environmentId: "sophia-run-room", workers, orchestrator, conductor,
  });
  await connected.open();
  const result = await connected.runTask({ id: "task-b", goal: "verify local task" });
  assert.equal(result.result.verdict, 1);
  assert.equal((await connected.readWorkspace()).workspace.task_history[0].worker_count, 1);
});

test("environment rejects mismatched local environment identifiers", async (t) => {
  const f = await fixture(t);
  const env = createSophiaEnvironment({ ...f, environmentId: "sophia-other-room" });
  await env.open();
  await env.close();
  const wrong = createSophiaEnvironment({ ...f, environmentId: "sophia-third-room" });
  await assert.rejects(wrong.open(), /different environmentId/);
});

test("local floor validates owner, schema, and size before writing", async (t) => {
  const f = await fixture(t);
  await assert.rejects(f.localFloor.write({ schema: "wrong", owner: "Zachary Dakota Hulse", subject: "Sophia", revision: 0 }), /schema/);
  await assert.rejects(f.localFloor.write({
    schema: "heavenzfire.sophia.workspace.v1",
    owner: "someone else", subject: "Sophia", revision: 0,
  }), /ownership/);
});

test("sixteen local workers execute copy-test-repeat with independent ternary consensus", async (t) => {
  const f = await fixture(t);
  const stageCounts = { copy: 0, test: 0, repeat: 0 };
  const workers = Array.from({ length: 16 }, (_, index) => ({
    id: `local-worker-${String(index + 1).padStart(2, "0")}`,
    run: async (task, context) => {
      stageCounts[context.stage] += 1;
      return { taskId: task.id, workerId: context.workerId, stage: context.stage };
    },
  }));
  let gateCalls = 0;
  const reviewers = [
    { id: "reviewer-alpha", review: async () => 1 },
    { id: "reviewer-beta", review: async () => 1 },
  ];
  const env = createSophiaEnvironment({
    ...f,
    environmentId: "sophia-sixteen-worker-room",
    workers,
    qualityGates: [async () => { gateCalls += 1; return gateCalls === 2; }],
    reviewers,
    maxConcurrency: 16,
    maxAttempts: 2,
    conductor: { conduct: async (task) => ({ taskId: task.id, mode: "injected" }) },
  });
  await env.open();
  const outcome = await env.runTask({ id: "sixteen-worker-validation" });
  assert.equal(outcome.result.verdict, 1);
  assert.equal(outcome.result.attempts, 2);
  assert.deepEqual(stageCounts, { copy: 16, test: 32, repeat: 16 });
  assert.equal((await env.readWorkspace()).workspace.task_history[0].worker_count, 16);
});

test("missing independent approvals abstain and failed quality gates reject", async (t) => {
  const f = await fixture(t);
  const workers = [{ id: "worker-a", run: async () => ({ ok: true }) }];
  const conductor = { conduct: async () => ({ plan: "local" }) };
  const abstain = createSophiaEnvironment({
    ...f,
    environmentId: "sophia-abstain-room",
    workers,
    conductor,
    reviewers: [{ id: "only-reviewer", review: async () => 1 }],
  });
  await abstain.open();
  const noQuorum = await abstain.runTask({ id: "no-quorum" });
  assert.equal(noQuorum.result.verdict, 0);

  const f2 = await fixture(t);
  const reject = createSophiaEnvironment({
    ...f2,
    environmentId: "sophia-reject-room",
    workers,
    conductor,
    qualityGates: [async () => false],
    reviewers: [
      { id: "reviewer-a", review: async () => 1 },
      { id: "reviewer-b", review: async () => 1 },
    ],
    maxAttempts: 2,
  });
  await reject.open();
  const failedGate = await reject.runTask({ id: "failed-gate" });
  assert.equal(failedGate.result.verdict, -1);
  assert.equal(failedGate.result.attempts, 2);
});
