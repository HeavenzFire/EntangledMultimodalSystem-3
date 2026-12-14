/**
 * Privacy-preserving bridge from UF-05 webcam lifecycle to the local shared ledger.
 *
 * This adapter publishes lifecycle metadata only. It never receives or forwards
 * frames, streams, device identifiers, camera labels, or audio.
 */
const ALLOWED_REASONS = new Set([
  "user-stop", "disconnect", "device-switch", "track-ended",
  "page-lifecycle", "start-failed", "dispose",
]);

export function createWebcamEventReporter({
  ledger,
  clock = () => new Date(),
  idFactory,
  onError = () => {},
} = {}) {
  if (!ledger || typeof ledger.append !== "function") {
    throw new TypeError("A local shared ledger with append(event) is required.");
  }
  let sequence = 0;

  return function reportWebcamState(change = {}) {
    try {
      const occurredAt = clock();
      const timestamp = occurredAt instanceof Date
        ? occurredAt.toISOString()
        : new Date(occurredAt).toISOString();
      sequence += 1;
      const eventId = idFactory
        ? idFactory({ sequence, timestamp })
        : globalThis.crypto?.randomUUID?.() || `uf05-webcam-${timestamp}-${sequence}`;

      const event = Object.freeze({
        schema: "heavenzfire.event.v1",
        event_id: eventId,
        occurred_at: timestamp,
        source: "uf-05.webcam-eyes",
        event_type: "webcam.state.changed",
        payload: Object.freeze({
          component: "webcam-eyes",
          state: typeof change.state === "string" ? change.state : "unknown",
          reason: ALLOWED_REASONS.has(change.reason) ? change.reason : undefined,
          shutdown_verified: typeof change.shutdown?.verified === "boolean"
            ? change.shutdown.verified
            : undefined,
        }),
      });

      try {
        const result = ledger.append(event);
        if (result && typeof result.then === "function") {
          Promise.resolve(result).catch((error) => {
            try { onError(error); } catch { /* reporting must not interrupt camera cleanup */ }
          });
        }
      } catch (error) {
        try { onError(error); } catch { /* reporting must not interrupt camera cleanup */ }
      }
      return event;
    } catch (error) {
      try { onError(error); } catch { /* reporting must not interrupt camera cleanup */ }
      return null;
    }
  };
}
