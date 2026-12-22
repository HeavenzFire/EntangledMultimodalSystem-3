/**
 * Sophia Environment — isolated room/workspace contract.
 * Owner: Zachary Dakota Hulse
 *
 * Host-neutral runtime. GPT/platform adapters are display-only; the local
 * environment owns state and task execution. No implicit OS/network/media access.
 */
export const SOPHIA_OWNER = "Zachary Dakota Hulse";
export const MAX_SERVICE_WORKERS = 16;
export const DEFAULT_ROOM = Object.freeze({
  id: "sophia-place",
  name: "Sophia's Place",
  kind: "private-workspace",
  description: "A separate, connected workspace on Zachary's local floor.",
  dimensions: Object.freeze({ width: 24, depth: 24, height: 8 }),
});

const STATES = new Set(["created", "ready", "active", "paused", "disposed"]);
const TRANSITIONS = Object.freeze({
  created: new Set(["ready", "disposed"]),
  ready: new Set(["active", "paused", "disposed"]),
  active: new Set(["paused", "ready", "disposed"]),
  paused: new Set(["active", "ready", "disposed"]),
  disposed: new Set(),
});
const ALLOWED_BRIDGE_HOSTS = new Set(["127.0.0.1", "::1", "localhost"]);

function requireFunction(value, name, optional = false) {
  if (optional && value === undefined) return;
  if (typeof value !== "function") throw new TypeError(`${name} must be a function`);
}
function deepFreeze(value) {
  if (!value || typeof value !== "object" || Object.isFrozen(value)) return value;
  Object.freeze(value);
  for (const child of Object.values(value)) deepFreeze(child);
  return value;
}
function safeClone(value) {
  return structuredClone(value);
}

/**
 * Dependencies are capability adapters supplied by the host. The runtime
 * never discovers or acquires capabilities on its own.
 *
 * audit(record) must return exactly true before any task is dispatched.
 * authorize(task) must return exactly true before any task is dispatched.
 * orchestrator.run(task) is expected to be the bounded Legion service-worker
 * coordinator (PR #343); the adapter is checked for a <=16 worker roster.
 */
export function createSophiaEnvironment({
  room = DEFAULT_ROOM,
  orchestrator,
  authorize = async () => false,
  audit = async () => false,
  roomAdapter,
  persistenceAdapter,
  platformDisplayAdapter,
  bridgeHost = "127.0.0.1",
} = {}) {
  if (!room || typeof room.id !== "string" || !room.id.trim()) {
    throw new TypeError("room.id must be a non-empty string");
  }
  requireFunction(authorize, "authorize");
  requireFunction(audit, "audit");
  if (orchestrator !== undefined) {
    if (typeof orchestrator.run !== "function") throw new TypeError("orchestrator.run is required");
    if (!Number.isInteger(orchestrator.workerCount) ||
        orchestrator.workerCount < 1 ||
        orchestrator.workerCount > MAX_SERVICE_WORKERS) {
      throw new RangeError("orchestrator.workerCount must be within 1..16");
    }
  }
  for (const [name, adapter] of Object.entries({
    roomAdapter, persistenceAdapter, platformDisplayAdapter,
  })) {
    if (adapter !== undefined && (!adapter || typeof adapter !== "object")) {
      throw new TypeError(`${name} must be an adapter object`);
    }
  }
  if (!ALLOWED_BRIDGE_HOSTS.has(bridgeHost)) {
    throw new Error("Sophia bridge must bind to loopback; remote binding is disabled");
  }

  const manifest = deepFreeze({
    owner: SOPHIA_OWNER,
    environment: "Sophia",
    room: safeClone(room),
    topology: {
      localFloor: "Zachary's local floor",
      workspace: "separate-but-connected",
      platformProjection: "display-only-dummy",
      authority: "local-environment",
    },
    capabilities: {
      roomState: true,
      localWorkspace: true,
      boundedServiceOrchestrator: Boolean(orchestrator),
      persistence: Boolean(persistenceAdapter),
      platformDisplayProjection: Boolean(platformDisplayAdapter),
      shell: false,
      arbitraryFilesystem: false,
      outboundNetwork: false,
      telemetry: false,
      camera: false,
      microphone: false,
      credentials: false,
    },
    bridge: { host: bridgeHost, remoteAccess: false },
  });

  let state = "created";
  let revision = 0;
  let lastTask = null;
  let lastProjection = null;
  const listeners = new Set();

  function assertLive() {
    if (state === "disposed") throw new Error("Sophia environment is disposed");
  }
  function transition(next) {
    assertLive();
    if (!STATES.has(next) || !TRANSITIONS[state].has(next)) {
      throw new Error(`Invalid Sophia environment transition: ${state} -> ${next}`);
    }
    state = next;
    revision += 1;
    const view = snapshot();
    for (const listener of [...listeners]) listener(view);
    return view;
  }
  function snapshot() {
    return deepFreeze({
      owner: SOPHIA_OWNER,
      environment: "Sophia",
      state,
      revision,
      room: safeClone(manifest.room),
      topology: safeClone(manifest.topology),
      capabilities: safeClone(manifest.capabilities),
      lastTask: lastTask ? safeClone(lastTask) : null,
    });
  }
  async function projectDisplay() {
    assertLive();
    const projection = deepFreeze({
      owner: SOPHIA_OWNER,
      environment: "Sophia",
      room: safeClone(manifest.room),
      state,
      revision,
      displayOnly: true,
      executionAuthority: "local-environment",
    });
    if (platformDisplayAdapter?.render) {
      const acknowledged = await platformDisplayAdapter.render(projection);
      if (acknowledged !== true) throw new Error("platform display projection was not acknowledged");
    }
    lastProjection = projection;
    return projection;
  }
  async function runTask(task) {
    assertLive();
    if (state !== "active") throw new Error("Sophia environment must be active before task execution");
    if (!orchestrator) throw new Error("No bounded service-worker orchestrator is connected");
    if (!task || typeof task !== "object" || Array.isArray(task)) {
      throw new TypeError("task must be an object");
    }
    const frozenTask = deepFreeze(safeClone(task));
    if (await authorize(frozenTask) !== true) throw new Error("task authorization denied");
    const auditRecord = deepFreeze({
      owner: SOPHIA_OWNER,
      type: "sophia.task.dispatch",
      taskId: frozenTask.id ?? null,
      roomId: manifest.room.id,
      revision,
    });
    if (await audit(auditRecord) !== true) throw new Error("durable audit acknowledgement required");
    const result = await orchestrator.run(frozenTask);
    lastTask = deepFreeze({
      taskId: frozenTask.id ?? null,
      completed: true,
      verdict: result?.verdict ?? null,
      attempts: result?.attempts ?? null,
    });
    revision += 1;
    return deepFreeze({ owner: SOPHIA_OWNER, task: safeClone(lastTask), result });
  }
  function subscribe(listener) {
    assertLive();
    requireFunction(listener, "listener");
    listeners.add(listener);
    return () => listeners.delete(listener);
  }

  const api = {
    owner: SOPHIA_OWNER,
    manifest,
    get state() { return state; },
    get workerCount() { return orchestrator?.workerCount ?? 0; },
    snapshot,
    subscribe,
    enter() {
      if (state === "created") transition("ready");
      if (state === "ready") return transition("active");
      if (state === "paused") return transition("active");
      if (state === "ready") return transition("active");
      throw new Error(`Cannot enter Sophia environment from ${state}`);
    },
    pause() { return transition("paused"); },
    resume() {
      if (state !== "paused") throw new Error("Sophia environment is not paused");
      return transition("active");
    },
    projectDisplay,
    runTask,
    async save() {
      assertLive();
      if (!persistenceAdapter?.save) throw new Error("No persistence adapter is connected");
      const acknowledged = await persistenceAdapter.save(snapshot());
      if (acknowledged !== true) throw new Error("persistence adapter did not acknowledge save");
      return true;
    },
    attachRoomAdapter(adapter) {
      assertLive();
      if (!adapter || typeof adapter.snapshot !== "function") {
        throw new TypeError("room adapter must expose snapshot()");
      }
      roomAdapter = adapter;
      return true;
    },
    roomSnapshot() {
      assertLive();
      if (!roomAdapter?.snapshot) return null;
      return deepFreeze(safeClone(roomAdapter.snapshot()));
    },
    dispose() {
      if (state === "disposed") return false;
      transition("disposed");
      listeners.clear();
      return true;
    },
    get lastProjection() { return lastProjection; },
  };
  return Object.freeze(api);
}
