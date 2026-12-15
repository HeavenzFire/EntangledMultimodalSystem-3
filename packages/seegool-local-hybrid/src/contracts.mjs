/**
 * W14 — Seegool Local/Hybrid Sovereign
 * Creator: Zachary Dakota Hulse
 *
 * Transport- and storage-neutral contracts. Adapters are injected by the
 * application; importing this module performs no I/O and makes no network calls.
 */

export const CONTRACT_VERSION = "seegool.runtime.v1";

export const DATA_CLASSIFICATIONS = Object.freeze([
  "public", "user-data", "sensitive", "secret",
]);

export const LOCALITY = Object.freeze({
  LOCAL_ONLY: "local-only",
  LOCAL_PREFERRED: "local-preferred",
  USER_APPROVED_REMOTE: "user-approved-remote",
});

export function createOperationEnvelope(input) {
  const required = ["operationId", "caller", "capability", "idempotencyKey"];
  for (const key of required) {
    if (typeof input?.[key] !== "string" || input[key].trim() === "") {
      throw new TypeError(`Missing required operation field: ${key}`);
    }
  }
  const classification = input.dataClassification ?? "user-data";
  if (!DATA_CLASSIFICATIONS.includes(classification)) {
    throw new TypeError("Unknown data classification");
  }
  const locality = input.locality ?? LOCALITY.LOCAL_ONLY;
  if (!Object.values(LOCALITY).includes(locality)) throw new TypeError("Unknown locality policy");

  return Object.freeze({
    contractVersion: CONTRACT_VERSION,
    operationId: input.operationId,
    caller: input.caller,
    capability: input.capability,
    idempotencyKey: input.idempotencyKey,
    dataClassification: classification,
    locality,
    payload: input.payload,
    createdAt: input.createdAt ?? new Date().toISOString(),
  });
}

/**
 * Select an execution target without silently escalating to remote compute.
 * A remote target is considered only with explicit per-operation approval.
 */
export function selectExecutionTarget({ localAvailable, remoteAvailable, locality, remoteApproved }) {
  if (localAvailable) return "local";
  if (locality !== LOCALITY.USER_APPROVED_REMOTE || remoteApproved !== true) return "unavailable";
  if (remoteAvailable) return "remote";
  return "unavailable";
}

/** In-memory reference queue for contract tests and adapters; not durable storage. */
export function createOutbox() {
  const entries = new Map();
  return Object.freeze({
    enqueue(envelope) {
      if (!envelope?.idempotencyKey) throw new TypeError("Envelope requires idempotencyKey");
      const existing = entries.get(envelope.idempotencyKey);
      if (existing) return existing;
      const entry = Object.freeze({ envelope, state: "pending" });
      entries.set(envelope.idempotencyKey, entry);
      return entry;
    },
    list() { return [...entries.values()]; },
    acknowledge(idempotencyKey) {
      const entry = entries.get(idempotencyKey);
      if (!entry) return false;
      entries.set(idempotencyKey, Object.freeze({ ...entry, state: "acknowledged" }));
      return true;
    },
  });
}
