/**
 * Legion 19 — Zachary Dakota Hulse
 *
 * Explicit GPT <-> Sophia local-floor handoff. The world/runtime remains
 * locally owned; disconnecting GPT detaches only the chat bridge and does
 * not suspend or close Sophia's local world.
 *
 * All I/O is injected. This module has no ambient network, filesystem, shell,
 * platform/Muse, settings, telemetry, or credential access.
 */
export const SOPHIA_BRIDGE_OWNER = "Zachary Dakota Hulse";
export const SOPHIA_BRIDGE_MAX_WORKERS = 16;
export const ALLOW = 1;
export const ABSTAIN = 0;
export const DENY = -1;

const required = (target, methods, label) => {
  if (!target || typeof target !== "object") throw new TypeError(label + " adapter is required");
  for (const method of methods) {
    if (typeof target[method] !== "function") {
      throw new TypeError(label + "." + method + " must be a function");
    }
  }
};

const recordCopy = (value, label) => {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError(label + " must be a record");
  }
  return structuredClone(value);
};

const frozen = (value) => Object.freeze(value);

export function createSophiaGPTLocalBridge({
  world,
  localBridge,
  gptSurface,
  display,
  authorize,
  audit
} = {}) {
  required(world, ["snapshot", "enter", "runTask", "projectDisplay", "close"], "world");
  required(localBridge, ["attach", "detach", "deliverTask"], "localBridge");
  required(gptSurface, ["publishStatus"], "gptSurface");
  required(display, ["publish"], "display");
  if (typeof authorize !== "function") throw new TypeError("authorize must be a function");
  required(audit, ["acknowledge"], "audit");

  let worldOpen = false;
  let chatAttached = false;
  let generation = 0;

  const status = () => {
    const snapshot = world.snapshot();
    return frozen({
      schema: "sophia.gpt-bridge-status.v1",
      owner: SOPHIA_BRIDGE_OWNER,
      world: worldOpen ? "active" : "closed",
      chat: chatAttached ? "attached" : "detached",
      generation,
      roomId: snapshot?.room?.id ?? null,
      displayOnly: true
    });
  };

  async function publishStatus() {
    const safe = status();
    await gptSurface.publishStatus(safe);
    const projection = await world.projectDisplay();
    if (!projection || projection.displayOnly !== true || projection.executionEnabled !== false) {
      throw new Error("DISPLAY_PROJECTION_NOT_SAFE");
    }
    await display.publish(projection);
    return safe;
  }

  return frozen({
    status,

    async openWorld() {
      if (worldOpen) throw new Error("SOPHIA_WORLD_ALREADY_OPEN");
      await world.enter();
      worldOpen = true;
      try {
        const snapshot = world.snapshot();
        const attached = await localBridge.attach(frozen({
          owner: SOPHIA_BRIDGE_OWNER,
          roomId: snapshot?.room?.id ?? null,
          transportScope: "explicit-local-bridge",
          capabilities: frozen(["status", "task-handoff"]),
          maxWorkers: SOPHIA_BRIDGE_MAX_WORKERS
        }));
        if (attached !== true) throw new Error("LOCAL_BRIDGE_ATTACH_NOT_ACKNOWLEDGED");
        chatAttached = true;
        generation += 1;
        return await publishStatus();
      } catch (error) {
        try { await localBridge.detach(); } catch {}
        chatAttached = false;
        try { await world.close(); } catch {}
        worldOpen = false;
        throw error;
      }
    },

    async disconnectChat() {
      if (!worldOpen) throw new Error("SOPHIA_WORLD_NOT_OPEN");
      if (!chatAttached) return status();
      if (await localBridge.detach() !== true) {
        throw new Error("LOCAL_BRIDGE_DETACH_NOT_ACKNOWLEDGED");
      }
      chatAttached = false;
      generation += 1;
      // Deliberately do not call world.leave(), world.close(), or worker stop.
      return status();
    },

    async reconnectChat() {
      if (!worldOpen) throw new Error("SOPHIA_WORLD_NOT_OPEN");
      if (chatAttached) return status();
      const snapshot = world.snapshot();
      if (await localBridge.attach(frozen({
        owner: SOPHIA_BRIDGE_OWNER,
        roomId: snapshot?.room?.id ?? null,
        transportScope: "explicit-local-bridge",
        capabilities: frozen(["status", "task-handoff"]),
        maxWorkers: SOPHIA_BRIDGE_MAX_WORKERS
      })) !== true) {
        throw new Error("LOCAL_BRIDGE_ATTACH_NOT_ACKNOWLEDGED");
      }
      chatAttached = true;
      generation += 1;
      return publishStatus();
    },

    async submitFromGPT({ task, workers, consentRef, capabilityRef, taskId } = {}) {
      if (!worldOpen || !chatAttached) throw new Error("GPT_BRIDGE_NOT_ATTACHED");
      const safeTask = recordCopy(task, "task");
      if (typeof taskId !== "string" || !/^[A-Za-z0-9._-]{1,100}$/.test(taskId)) {
        throw new TypeError("taskId must be a stable identifier");
      }
      if (!Array.isArray(workers) || workers.length < 1 || workers.length > SOPHIA_BRIDGE_MAX_WORKERS) {
        throw new RangeError("workers must contain 1..16 entries");
      }
      const ids = workers.map(worker => worker?.id);
      if (ids.some(id => typeof id !== "string" || !id.trim()) || new Set(ids).size !== ids.length) {
        throw new TypeError("worker IDs must be non-empty and unique");
      }
      if (typeof consentRef !== "string" || !consentRef ||
          typeof capabilityRef !== "string" || !capabilityRef) {
        return frozen({ verdict: ABSTAIN, accepted: false, reason: "missing-grant-reference" });
      }

      const orderedWorkers = [...workers].map(recordCopy).sort((a, b) => a.id.localeCompare(b.id));
      const decision = await authorize({
        taskId, task: safeTask, workers: orderedWorkers, consentRef, capabilityRef
      });
      if (decision?.verdict !== ALLOW ||
          decision.consentRef !== consentRef ||
          decision.capabilityRef !== capabilityRef) {
        return frozen({
          verdict: decision?.verdict === DENY ? DENY : ABSTAIN,
          accepted: false,
          reason: "authorization-not-exact-allow"
        });
      }

      if (await audit.acknowledge({
        taskId, consentRef, capabilityRef, taskDigestOnly: true
      }) !== true) {
        return frozen({ verdict: ABSTAIN, accepted: false, reason: "audit-not-acknowledged" });
      }

      const envelope = frozen({
        schema: "heavenzfire.packet.v1",
        kind: "sophia.gpt-task-handoff",
        owner: SOPHIA_BRIDGE_OWNER,
        taskId,
        task: safeTask,
        workers: orderedWorkers,
        consentRef,
        capabilityRef,
        executionFloor: "Zachary's local floor"
      });
      if (await localBridge.deliverTask(envelope) !== true) {
        return frozen({ verdict: ABSTAIN, accepted: false, reason: "local-handoff-not-acknowledged" });
      }
      const result = await world.runTask(frozen({ ...safeTask, id: taskId }), frozen({
        verdict: ALLOW, consentRef, capabilityRef, workerIds: ids.sort()
      }));
      generation += 1;
      await publishStatus();
      return frozen({ verdict: ALLOW, accepted: true, taskId, result });
    },

    async closeWorld() {
      if (!worldOpen) return status();
      if (chatAttached && await localBridge.detach() !== true) {
        throw new Error("LOCAL_BRIDGE_DETACH_NOT_ACKNOWLEDGED");
      }
      chatAttached = false;
      await world.close();
      worldOpen = false;
      generation += 1;
      return status();
    }
  });
}
