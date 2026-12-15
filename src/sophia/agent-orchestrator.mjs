import { Worker } from "node:worker_threads";
import { fileURLToPath } from "node:url";
import { TERNARY, SOPHIA_OWNER } from "./environment.mjs";

const WORKER_URL = new URL("./agent-worker.mjs", import.meta.url);
const ROLES = Object.freeze([
  "planner", "builder", "tester", "adversary",
  "verifier", "documenter", "security", "privacy",
  "performance", "reliability", "integration", "recovery",
  "provenance", "quality", "cross-checker", "coordinator",
]);

export class AgentOrchestrator {
  #workers = [];
  #pending = new Map();
  #queue = [];
  #nextTask = 1;
  #closed = false;

  constructor({ owner = SOPHIA_OWNER, size = 16 } = {}) {
    if (owner !== SOPHIA_OWNER) throw new Error("Orchestrator owner mismatch");
    if (!Number.isInteger(size) || size !== 16)
      throw new RangeError("Legion 8 requires exactly 16 service workers");
    this.owner = owner;
    for (let i = 0; i < size; i++) {
      const worker = new Worker(fileURLToPath(WORKER_URL), {
        workerData: { workerId: i + 1, role: ROLES[i] },
      });
      const slot = { worker, workerId: i + 1, role: ROLES[i], busy: false };
      worker.on("message", message => this.#onMessage(slot, message));
      worker.on("error", error => this.#onWorkerError(slot, error));
      worker.on("exit", code => {
        if (!this.#closed && code !== 0)
          this.#onWorkerError(slot, new Error("worker exited: " + code));
      });
      this.#workers.push(slot);
    }
  }

  get size() { return this.#workers.length; }
  get activeWorkers() { return this.#workers.filter(w => !w.busy).length; }

  #onMessage(slot, message) {
    if (message.type === "stopped") return;
    const pending = this.#pending.get(message.taskId);
    if (!pending) return;
    this.#pending.delete(message.taskId);
    slot.busy = false;
    if (message.type === "error") pending.reject(new Error(message.error));
    else pending.resolve(Object.freeze({
      workerId: message.workerId,
      role: message.role,
      result: message.result,
    }));
    this.#pump();
  }

  #onWorkerError(slot, error) {
    const task = [...this.#pending.entries()].find(([, p]) => p.slot === slot);
    if (task) {
      this.#pending.delete(task[0]);
      slot.busy = false;
      task[1].reject(error);
    }
    this.#pump();
  }

  #pump() {
    if (this.#closed) return;
    for (const slot of this.#workers) {
      if (slot.busy || this.#queue.length === 0) continue;
      const item = this.#queue.shift();
      slot.busy = true;
      item.slot = slot;
      this.#pending.set(item.taskId, item);
      slot.worker.postMessage({
        type: "task",
        taskId: item.taskId,
        operation: item.operation,
        payload: item.payload,
      });
    }
  }

  run(operation, payload) {
    if (this.#closed) return Promise.reject(new Error("Orchestrator is closed"));
    if (!["copy", "digest", "validate-json"].includes(operation))
      return Promise.reject(new Error("Unsupported service operation"));
    const taskId = this.#nextTask++;
    return new Promise((resolve, reject) => {
      this.#queue.push({ taskId, operation, payload, resolve, reject, slot: null });
      this.#pump();
    });
  }

  /** Three independent worker executions must agree on the same SHA-256. */
  async crossVerify(payload) {
    const results = await Promise.all([
      this.run("digest", payload),
      this.run("digest", payload),
      this.run("digest", payload),
    ]);
    const digests = results.map(x => x.result);
    const unanimous = digests.every(x => x === digests[0]);
    return Object.freeze({
      owner: this.owner,
      decision: unanimous ? TERNARY.ALLOW : TERNARY.DENY,
      consensus: unanimous ? "unanimous" : "divergent",
      workerIds: results.map(x => x.workerId),
      digest: unanimous ? digests[0] : null,
    });
  }

  /** Copy -> validate -> repeat verification; bounded and deterministic. */
  async copyTestRepeat(payload, { repeats = 2 } = {}) {
    if (!Number.isInteger(repeats) || repeats < 1 || repeats > 5)
      throw new RangeError("repeats must be an integer within [1, 5]");
    const copy = await this.run("copy", payload);
    const validation = await this.run("validate-json", copy.result);
    const checks = [];
    for (let i = 0; i < repeats; i++) checks.push(await this.crossVerify(copy.result));
    const pass = validation.result.valid &&
      checks.every(x => x.decision === TERNARY.ALLOW);
    return Object.freeze({
      owner: this.owner,
      copied: true,
      validation: validation.result,
      repeats: checks.length,
      qualityGate: pass ? TERNARY.ALLOW : TERNARY.DENY,
      checks,
      artifact: copy.result,
    });
  }

  async close() {
    if (this.#closed) return;
    this.#closed = true;
    for (const item of this.#queue) item.reject(new Error("Orchestrator closed"));
    this.#queue.length = 0;
    for (const [id, item] of this.#pending) {
      this.#pending.delete(id);
      item.reject(new Error("Orchestrator closed"));
    }
    await Promise.all(this.#workers.map(({ worker }) => worker.terminate()));
    this.#workers.length = 0;
  }
}
