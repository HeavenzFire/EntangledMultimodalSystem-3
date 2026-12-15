/**
 * W14 — Seegool Local/Hybrid Sovereign
 * Creator: Zachary Dakota Hulse
 */
import test from "node:test";
import assert from "node:assert/strict";
import { createOperationEnvelope } from "../src/contracts.mjs";
import { createWorkerRegistry } from "../src/worker-registry.mjs";

test("worker registry exposes only explicitly registered capabilities", async () => {
  const registry = createWorkerRegistry();
  registry.register({
    workerId: "W01",
    capabilities: ["search.query"],
    handler: async (envelope) => ({ query: envelope.payload.query }),
  });
  const envelope = createOperationEnvelope({
    operationId: "q1", caller: "W01", capability: "search.query",
    idempotencyKey: "q1", payload: { query: "offline" },
  });
  assert.deepEqual(await registry.dispatch(envelope), {
    ok: true, result: { query: "offline" },
  });
  assert.deepEqual(await registry.dispatch({ ...envelope, capability: "search.delete" }), {
    ok: false, code: "CAPABILITY_NOT_DECLARED",
  });
});

test("registry rejects duplicate workers and incompatible contract versions", () => {
  const registry = createWorkerRegistry();
  const worker = { workerId: "W08", capabilities: ["identity.verify"], handler: () => true };
  registry.register(worker);
  assert.throws(() => registry.register(worker), /already registered/);
  assert.throws(() => registry.register({
    ...worker, workerId: "W09", contractVersion: "unknown",
  }), /Unsupported worker contract/);
});
