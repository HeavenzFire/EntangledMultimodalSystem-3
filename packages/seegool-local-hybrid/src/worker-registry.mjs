/**
 * W14 — Seegool Local/Hybrid Sovereign
 * Creator: Zachary Dakota Hulse
 *
 * In-process worker capability registry. Registration is explicit and local;
 * this module performs no discovery, network access, or telemetry.
 */
import { CONTRACT_VERSION } from "./contracts.mjs";

export function createWorkerRegistry() {
  const workers = new Map();

  return Object.freeze({
    register({ workerId, contractVersion = CONTRACT_VERSION, capabilities, handler }) {
      if (typeof workerId !== "string" || !workerId.trim()) throw new TypeError("workerId required");
      if (contractVersion !== CONTRACT_VERSION) throw new Error("Unsupported worker contract version");
      if (!Array.isArray(capabilities) || capabilities.length === 0 ||
          capabilities.some((c) => typeof c !== "string" || !c.trim())) {
        throw new TypeError("Worker must declare non-empty capability names");
      }
      if (typeof handler !== "function") throw new TypeError("Worker handler required");
      if (workers.has(workerId)) throw new Error("Worker already registered");
      workers.set(workerId, Object.freeze({
        workerId, contractVersion, capabilities: new Set(capabilities), handler,
      }));
      return true;
    },

    list() {
      return [...workers.values()].map(({ workerId, contractVersion, capabilities }) =>
        Object.freeze({ workerId, contractVersion, capabilities: [...capabilities].sort() }));
    },

    async dispatch(envelope, context = {}) {
      if (!envelope || envelope.contractVersion !== CONTRACT_VERSION) {
        return Object.freeze({ ok: false, code: "CONTRACT_MISMATCH" });
      }
      const worker = workers.get(envelope.caller);
      if (!worker) return Object.freeze({ ok: false, code: "WORKER_UNAVAILABLE" });
      if (!worker.capabilities.has(envelope.capability)) {
        return Object.freeze({ ok: false, code: "CAPABILITY_NOT_DECLARED" });
      }
      const result = await worker.handler(envelope, Object.freeze({ ...context }));
      return Object.freeze({ ok: true, result });
    },
  });
}
