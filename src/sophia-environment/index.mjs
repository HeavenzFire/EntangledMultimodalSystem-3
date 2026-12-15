/**
 * Sophia's independent workspace boundary.
 * Owner: Zachary Dakota Hulse
 *
 * This module composes an existing room engine, an explicitly configured local
 * floor store, a read-only display projection, a conductor callback, and the
 * sibling Legion 3 orchestrator. It grants no ambient capabilities.
 */
import { SOPHIA_WORKSPACE_SCHEMA } from "./local-floor-store.mjs";
import { createLegion3Orchestrator } from "../legion3/orchestrator.mjs";

export const SOPHIA_ENVIRONMENT_OWNER = "Zachary Dakota Hulse";
export const SOPHIA_ENVIRONMENT_SUBJECT = "Sophia";
export const SOPHIA_MAX_WORKERS = 16;

function plainObject(value, label) {
  if (!value || typeof value !== "object" || Array.isArray(value) ||
      (Object.getPrototypeOf(value) !== Object.prototype && Object.getPrototypeOf(value) !== null)) {
    throw new TypeError(`${label} must be a plain object`);
  }
  return value;
}

function jsonClone(value, label) {
  let encoded;
  try {
    encoded = JSON.stringify(value);
  } catch {
    throw new TypeError(`${label} must be JSON-serializable`);
  }
  if (typeof encoded !== "string") throw new TypeError(`${label} must be JSON-serializable`);
  return JSON.parse(encoded);
}

function freezeDeep(value) {
  if (value && typeof value === "object" && !Object.isFrozen(value)) {
    Object.freeze(value);
    for (const child of Object.values(value)) freezeDeep(child);
  }
  return value;
}

export function createSophiaWorkerRoster(definitions = []) {
  if (!Array.isArray(definitions) || definitions.length > SOPHIA_MAX_WORKERS) {
    throw new RangeError(`worker definitions must contain 0..${SOPHIA_MAX_WORKERS} entries`);
  }
  const ids = new Set();
  const workers = definitions.map((definition, index) => {
    plainObject(definition, `worker ${index}`);
    if (typeof definition.id !== "string" || !definition.id.trim()) {
      throw new TypeError(`worker ${index} requires a non-empty id`);
    }
    if (ids.has(definition.id)) throw new Error(`duplicate worker id: ${definition.id}`);
    if (typeof definition.run !== "function") throw new TypeError(`worker ${definition.id} requires run()`);
    ids.add(definition.id);
    return Object.freeze({ id: definition.id, run: definition.run });
  }).sort((a, b) => a.id.localeCompare(b.id));
  return Object.freeze(workers);
}

function initialWorkspace(environmentId) {
  const now = new Date().toISOString();
  return {
    schema: SOPHIA_WORKSPACE_SCHEMA,
    owner: SOPHIA_ENVIRONMENT_OWNER,
    subject: SOPHIA_ENVIRONMENT_SUBJECT,
    environment_id: environmentId,
    revision: 0,
    created_at: now,
    updated_at: now,
    workspace: {
      title: "Sophia's Room",
      room: { width: 24, depth: 24, height: 8, engine: "src/room" },
      floor: { owner: SOPHIA_ENVIRONMENT_OWNER, mode: "local-only" },
      journal: [],
      artifacts: [],
      task_history: [],
    },
  };
}

function makeDisplayProjection(snapshot, status) {
  return freezeDeep({
    schema: "heavenzfire.sophia.display-projection.v1",
    owner: SOPHIA_ENVIRONMENT_OWNER,
    subject: SOPHIA_ENVIRONMENT_SUBJECT,
    environment_id: snapshot.environment_id,
    revision: snapshot.revision,
    status,
    title: snapshot.workspace.title,
    journal_count: snapshot.workspace.journal.length,
    artifact_count: snapshot.workspace.artifacts.length,
    task_count: snapshot.workspace.task_history.length,
    location: "Zachary's local floor",
    writable: false,
    source: "local-workspace-projection",
  });
}

export function createSophiaEnvironment({
  environmentId = "sophia-primary",
  room,
  localFloor,
  displayProjection = () => {},
  conductor,
  orchestrator,
  workers = [],
  qualityGates = [],
  reviewers = [],
  maxConcurrency = SOPHIA_MAX_WORKERS,
  maxAttempts = 2,
} = {}) {
  if (typeof environmentId !== "string" || !/^[a-z0-9][a-z0-9._-]{2,63}$/i.test(environmentId)) {
    throw new TypeError("environmentId must be a 3..64 character safe identifier");
  }
  if (!room || typeof room.addDisplay !== "function" || typeof room.addActor !== "function") {
    throw new TypeError("an existing Sophia RoomEngine instance is required");
  }
  if (!localFloor || typeof localFloor.read !== "function" || typeof localFloor.write !== "function") {
    throw new TypeError("an explicit local-floor store is required");
  }
  if (typeof displayProjection !== "function") throw new TypeError("displayProjection must be a function");
  if (conductor !== undefined && typeof conductor?.conduct !== "function") {
    throw new TypeError("conductor must expose conduct(task)");
  }
  if (orchestrator !== undefined && typeof orchestrator?.run !== "function") {
    throw new TypeError("orchestrator must expose run(task)");
  }
  const roster = createSophiaWorkerRoster(workers);
  const taskOrchestrator = orchestrator ?? (roster.length
    ? createLegion3Orchestrator({
        workers: roster,
        qualityGates,
        reviewers,
        maxConcurrency,
        maxAttempts,
      })
    : undefined);

  let snapshot = null;
  let status = "created";
  let queue = Promise.resolve();

  function serialize(operation) {
    const next = queue.then(operation);
    queue = next.catch(() => {});
    return next;
  }

  async function persist() {
    snapshot.revision += 1;
    snapshot.updated_at = new Date().toISOString();
    await localFloor.write(jsonClone(snapshot, "workspace"));
    await displayProjection(makeDisplayProjection(snapshot, status));
    return jsonClone(snapshot, "workspace");
  }

  function requireOpen() {
    if (status !== "open" || !snapshot) throw new Error("Sophia environment is not open");
  }

  return Object.freeze({
    owner: SOPHIA_ENVIRONMENT_OWNER,
    subject: SOPHIA_ENVIRONMENT_SUBJECT,
    room,
    workers: roster,

    get status() { return status; },

    async open() {
      return serialize(async () => {
        if (status === "open") return jsonClone(snapshot, "workspace");
        if (status !== "created") throw new Error("Sophia environment cannot be reopened after close");
        const stored = await localFloor.read();
        snapshot = stored ?? initialWorkspace(environmentId);
        if (snapshot.environment_id !== environmentId) {
          throw new Error("local workspace belongs to a different environmentId");
        }
        status = "open";
        if (stored) {
          await displayProjection(makeDisplayProjection(snapshot, status));
          return jsonClone(snapshot, "workspace");
        }
        return persist();
      });
    },

    async readWorkspace() {
      return serialize(async () => {
        requireOpen();
        return jsonClone(snapshot, "workspace");
      });
    },

    async appendJournalEntry(entry) {
      return serialize(async () => {
        requireOpen();
        const safe = plainObject(jsonClone(entry, "journal entry"), "journal entry");
        if (typeof safe.id !== "string" || !safe.id.trim()) {
          throw new TypeError("journal entry requires a stable id");
        }
        if (snapshot.workspace.journal.some((item) => item.id === safe.id)) {
          throw new Error(`duplicate journal entry id: ${safe.id}`);
        }
        snapshot.workspace.journal.push(safe);
        return persist();
      });
    },

    async addArtifact(artifact) {
      return serialize(async () => {
        requireOpen();
        const safe = plainObject(jsonClone(artifact, "artifact"), "artifact");
        if (typeof safe.id !== "string" || !safe.id.trim()) {
          throw new TypeError("artifact requires a stable id");
        }
        if (snapshot.workspace.artifacts.some((item) => item.id === safe.id)) {
          throw new Error(`duplicate artifact id: ${safe.id}`);
        }
        snapshot.workspace.artifacts.push(safe);
        return persist();
      });
    },

    async runTask(taskInput, options = {}) {
      return serialize(async () => {
        requireOpen();
        if (!conductor) throw new Error("conductor adapter is not configured; no conductor is invoked implicitly");
        if (!taskOrchestrator) throw new Error("Legion 3 orchestrator requires at least one configured worker");
        const task = plainObject(jsonClone(taskInput, "task"), "task");
        const plan = await conductor.conduct(jsonClone(task, "task"));
        const result = await taskOrchestrator.run({ ...task, conductor_plan: jsonClone(plan, "conductor plan") }, options);
        const history = {
          id: typeof task.id === "string" ? task.id : `task-${snapshot.workspace.task_history.length + 1}`,
          completed_at: new Date().toISOString(),
          verdict: Number.isInteger(result?.verdict) ? result.verdict : 0,
          attempts: Number.isInteger(result?.attempts) ? result.attempts : null,
          worker_count: roster.length,
        };
        snapshot.workspace.task_history.push(history);
        await persist();
        return jsonClone({ plan, result }, "task result");
      });
    },

    async close() {
      return serialize(async () => {
        if (status === "closed") return false;
        if (status === "created") {
          status = "closed";
          return true;
        }
        requireOpen();
        status = "closed";
        await persist();
        return true;
      });
    },

    getDisplayProjection() {
      if (!snapshot) return null;
      return makeDisplayProjection(snapshot, status);
    },
  });
}
