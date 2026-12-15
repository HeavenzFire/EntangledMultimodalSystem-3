/**
 * Legion 3 — bounded agentic service-worker coordinator.
 * Owner: Zachary Dakota Hulse
 * No implicit shell, filesystem, network, model, or credential access.
 */

export const LEGION3_OWNER = "Zachary Dakota Hulse";
export const MAX_WORKERS = 16;
export const VOTES = Object.freeze({ ACCEPT: 1, ABSTAIN: 0, REJECT: -1 });

function requireFunction(value, label) {
  if (typeof value !== "function") throw new TypeError(`${label} must be a function`);
}

function cloneAndFreezeTaskValue(value, ancestors = new WeakSet()) {
  if (value === null || typeof value === "string" || typeof value === "boolean") return value;
  if (typeof value === "number") {
    if (!Number.isFinite(value)) throw new TypeError("task numbers must be finite");
    return value;
  }
  if (typeof value !== "object") {
    throw new TypeError("task must contain only JSON-compatible values");
  }
  if (ancestors.has(value)) throw new TypeError("task must not contain cycles");
  ancestors.add(value);

  let clone;
  if (Array.isArray(value)) {
    clone = value.map((entry) => cloneAndFreezeTaskValue(entry, ancestors));
  } else {
    const prototype = Object.getPrototypeOf(value);
    if (prototype !== Object.prototype && prototype !== null) {
      throw new TypeError("task must contain only plain objects and arrays");
    }
    if (Object.getOwnPropertySymbols(value).length > 0) {
      throw new TypeError("task must not contain symbol keys");
    }
    clone = Object.create(prototype);
    for (const key of Object.keys(value)) {
      const descriptor = Object.getOwnPropertyDescriptor(value, key);
      if (!descriptor || !Object.hasOwn(descriptor, "value")) {
        throw new TypeError("task must not contain accessor properties");
      }
      Object.defineProperty(clone, key, {
        value: cloneAndFreezeTaskValue(descriptor.value, ancestors),
        enumerable: true,
        writable: false,
        configurable: false
      });
    }
  }

  ancestors.delete(value);
  return Object.freeze(clone);
}

function freezeTask(task) {
  if (!task || typeof task !== "object" || Array.isArray(task)) {
    throw new TypeError("task must be a plain object");
  }
  return cloneAndFreezeTaskValue(task);
}

/**
 * Creates a deterministic coordinator around caller-supplied, capability-limited workers.
 * Each worker receives a stage label: copy -> test -> repeat. Repeat is only invoked
 * after a failed quality gate and only while the explicit attempt budget remains.
 */
export function createLegion3Orchestrator({
  workers,
  qualityGates = [],
  reviewers = [],
  maxConcurrency = MAX_WORKERS,
  maxAttempts = 2,
} = {}) {
  if (!Array.isArray(workers) || workers.length === 0 || workers.length > MAX_WORKERS) {
    throw new RangeError(`workers must contain 1..${MAX_WORKERS} entries`);
  }
  if (!Number.isInteger(maxConcurrency) || maxConcurrency < 1 || maxConcurrency > MAX_WORKERS) {
    throw new RangeError(`maxConcurrency must be 1..${MAX_WORKERS}`);
  }
  if (!Number.isInteger(maxAttempts) || maxAttempts < 1 || maxAttempts > 5) {
    throw new RangeError("maxAttempts must be 1..5");
  }
  if (!Array.isArray(qualityGates) || !Array.isArray(reviewers)) {
    throw new TypeError("qualityGates and reviewers must be arrays");
  }
  if (qualityGates.length === 0) {
    throw new RangeError("at least one quality gate is required");
  }

  const ids = new Set();
  const roster = workers.map((worker) => {
    if (!worker || typeof worker.id !== "string" || !worker.id.trim()) {
      throw new TypeError("every worker requires a non-empty id");
    }
    if (ids.has(worker.id)) throw new Error(`duplicate worker id: ${worker.id}`);
    ids.add(worker.id);
    requireFunction(worker.run, `worker ${worker.id}.run`);
    return Object.freeze({ id: worker.id, run: worker.run });
  }).sort((a, b) => a.id.localeCompare(b.id));

  qualityGates.forEach((gate, i) => requireFunction(gate, `quality gate ${i}`));
  reviewers.forEach((reviewer, i) => {
    if (!reviewer || typeof reviewer.id !== "string" || !reviewer.id.trim()) {
      throw new TypeError(`reviewer ${i} requires a non-empty id`);
    }
    requireFunction(reviewer.review, `reviewer ${reviewer.id}.review`);
  });
  if (new Set(reviewers.map((r) => r.id)).size !== reviewers.length) {
    throw new Error("reviewer ids must be unique");
  }

  let cursor = 0;
  async function runBounded(items, limit, fn) {
    const results = new Array(items.length);
    let next = 0;
    async function runner() {
      while (true) {
        const index = next++;
        if (index >= items.length) return;
        results[index] = await fn(items[index], index);
      }
    }
    await Promise.all(Array.from({ length: Math.min(limit, items.length) }, runner));
    return results;
  }

  async function execute(taskInput, { signal } = {}) {
    const task = freezeTask(taskInput);
    if (signal?.aborted) throw new Error("task aborted before dispatch");
    let last = Object.freeze({});
    for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
      if (signal?.aborted) throw new Error("task aborted");
      const selected = roster.map((_, offset) => roster[(cursor + offset) % roster.length]);
      cursor = (cursor + 1) % roster.length;
      const copyStage = attempt === 1 ? "copy" : "repeat";
      const copyResults = await runBounded(selected, maxConcurrency, async (worker) => {
        if (signal?.aborted) throw new Error("task aborted");
        const result = await worker.run(task, Object.freeze({
          owner: LEGION3_OWNER, workerId: worker.id, stage: copyStage, attempt, signal,
        }));
        return Object.freeze({ workerId: worker.id, result });
      });
      const testResults = await runBounded(selected, maxConcurrency, async (worker) => {
        if (signal?.aborted) throw new Error("task aborted");
        const result = await worker.run(task, Object.freeze({
          owner: LEGION3_OWNER, workerId: worker.id, stage: "test", attempt, signal,
          priorResult: copyResults.find((entry) => entry.workerId === worker.id)?.result,
        }));
        return Object.freeze({ workerId: worker.id, result });
      });
      last = Object.freeze({ copy: Object.freeze(copyResults), test: Object.freeze(testResults) });

      const gateResults = [];
      for (let i = 0; i < qualityGates.length; i += 1) {
        let passed = false;
        try {
          passed = (await qualityGates[i](task, last)) === true;
        } catch {
          passed = false;
        }
        gateResults.push(Object.freeze({ gate: i, passed }));
      }
      const gatesPass = gateResults.length > 0 && gateResults.every((entry) => entry.passed);
      if (gatesPass || attempt === maxAttempts) {
        const ballots = await Promise.all(reviewers.map(async (reviewer) => {
          let vote = VOTES.ABSTAIN;
          try {
            const candidate = await reviewer.review(task, last, Object.freeze(gateResults.slice()));
            if (candidate === VOTES.ACCEPT || candidate === VOTES.REJECT) vote = candidate;
          } catch {
            vote = VOTES.ABSTAIN;
          }
          return Object.freeze({ reviewerId: reviewer.id, vote });
        }));
        const rejects = ballots.filter((b) => b.vote === VOTES.REJECT).length;
        const distinctAcceptors = new Set(ballots.filter((b) => b.vote === VOTES.ACCEPT).map((b) => b.reviewerId)).size;
        const verdict = !gatesPass || rejects > 0
          ? VOTES.REJECT
          : distinctAcceptors >= 2
            ? VOTES.ACCEPT
            : VOTES.ABSTAIN;
        return Object.freeze({
          owner: LEGION3_OWNER, taskId: task.id ?? null, attempts: attempt, stage: copyStage,
          stages: Object.freeze([copyStage, "test"]), workerResults: last,
          qualityGates: Object.freeze(gateResults),
          ballots: Object.freeze(ballots), verdict,
        });
      }
    }
    throw new Error("unreachable orchestration state");
  }

  return Object.freeze({
    owner: LEGION3_OWNER,
    workerCount: roster.length,
    async run(task, options) { return execute(task, options); },
    async runBatch(tasks, options) {
      if (!Array.isArray(tasks)) throw new TypeError("tasks must be an array");
      // Serialize tasks so the per-task worker ceiling is also the batch-wide ceiling.
      const results = [];
      for (const task of tasks) results.push(await execute(task, options));
      return results;
    },
  });
}
