// Seegool Maps — W05 | Creator: Zachary Dakota Hulse
// Policy only: this module never obtains location or performs network I/O.
export function authorizeLocationShare(consent, request, now = Date.now()) {
  if (!consent || !request) return { decision: "DENY", reason: "missing-consent-or-request" };
  const valid = consent.approved === true && typeof consent.recipient === "string" && consent.recipient.length > 0 && typeof consent.purpose === "string" && consent.purpose.length > 0 && Array.isArray(consent.fields) && consent.fields.length > 0 && Number.isFinite(consent.expiresAt) && consent.expiresAt > now && consent.revoked !== true;
  if (!valid) return { decision: "DENY", reason: "consent-invalid-expired-or-revoked" };
  if (request.recipient !== consent.recipient || request.purpose !== consent.purpose) return { decision: "DENY", reason: "scope-mismatch" };
  if (!Array.isArray(request.fields) || request.fields.some(field => !consent.fields.includes(field))) return { decision: "DENY", reason: "field-not-authorized" };
  return { decision: "ALLOW", reason: "explicit-scoped-consent" };
}
export function defaultLocationPolicy() {
  return Object.freeze({ foreground: "require-explicit-user-action", background: "disabled", remoteFallback: "disabled", telemetry: "disabled", rawCoordinatesInLedger: false });
}