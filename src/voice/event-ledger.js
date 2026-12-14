"use strict";

const CONTRACT = "heavenzfire.event.v1";
const ZERO_HASH = "0".repeat(64);
const FORBIDDEN_KEY = /(?:audio|transcript|utterance|raw.?text|secret|token|password|credential|payload.?text)/i;
const PAYLOAD_KEYS = Object.freeze({
  "voice.consent.granted": ["source"],
  "voice.consent.revoked": [],
  "voice.capture.started": ["deviceSelected", "sampleRate"],
  "voice.capture.stopped": [],
  "voice.ptt.started": [],
  "voice.ptt.stopped": [],
  "voice.transcript.metadata": ["characters", "partial", "language"],
  "voice.playback.started": ["characters"],
  "voice.playback.stopped": ["reason"],
  "voice.error": ["code"]
});
const ALLOWED_TYPES = new Set([
  "voice.consent.granted", "voice.consent.revoked", "voice.capture.started",
  "voice.capture.stopped", "voice.ptt.started", "voice.ptt.stopped",
  "voice.transcript.metadata", "voice.playback.started", "voice.playback.stopped",
  "voice.error"
]);

function canonical(value) {
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  return `{${Object.keys(value).sort().map(k => `${JSON.stringify(k)}:${canonical(value[k])}`).join(",")}}`;
}

function assertSafe(value, path = "payload", depth = 0) {
  if (depth > 8) throw new RangeError(`${path} exceeds maximum nesting depth`);
  if (value === null || ["string", "number", "boolean"].includes(typeof value)) {
    if (typeof value === "string" && value.length > 256) throw new RangeError(`${path} string exceeds 256 characters`);
    if (typeof value === "number" && !Number.isFinite(value)) throw new TypeError(`${path} must contain finite numbers`);
    return;
  }
  if (Array.isArray(value)) {
    if (value.length > 64) throw new RangeError(`${path} array exceeds 64 items`);
    value.forEach((item, i) => assertSafe(item, `${path}[${i}]`, depth + 1));
    return;
  }
  if (typeof value !== "object" || Object.getPrototypeOf(value) !== Object.prototype) {
    throw new TypeError(`${path} must contain only plain JSON data`);
  }
  const keys = Object.keys(value);
  if (keys.length > 64) throw new RangeError(`${path} has too many fields`);
  for (const key of keys) {
    if (FORBIDDEN_KEY.test(key)) throw new Error(`${path}.${key} is prohibited; voice event records must not contain audio or transcript content`);
    assertSafe(value[key], `${path}.${key}`, depth + 1);
  }
}

function assertEventPayload(type, payload) {
  if (!payload || typeof payload !== "object" || Array.isArray(payload) || Object.getPrototypeOf(payload) !== Object.prototype) throw new TypeError("event payload must be a plain object");
  assertSafe(payload);
  const allowed = PAYLOAD_KEYS[type];
  if (!allowed || Object.keys(payload).some(key => !allowed.includes(key))) {
    throw new Error(`Unsupported or privacy-sensitive field in ${type} event payload`);
  }
  const keys = Object.keys(payload);
  if (type === "voice.consent.granted" && payload.source !== "user-action") throw new Error("consent source must be user-action");
  if (type === "voice.capture.started" &&
      (typeof payload.deviceSelected !== "boolean" ||
       !(payload.sampleRate === null || (Number.isInteger(payload.sampleRate) && payload.sampleRate >= 8000 && payload.sampleRate <= 384000)))) {
    throw new TypeError("capture metadata requires a boolean deviceSelected and a valid sampleRate or null");
  }
  if (type === "voice.transcript.metadata" &&
      (!Number.isInteger(payload.characters) || payload.characters < 0 || payload.characters > 100000 ||
       typeof payload.partial !== "boolean" || typeof payload.language !== "string" ||
       !/^[a-z]{2,3}(?:-[A-Z]{2})?$/.test(payload.language) || keys.length !== 3)) {
    throw new TypeError("transcript metadata must contain only character count, partial flag, and language tag");
  }
  if (type === "voice.playback.started" &&
      (!Number.isInteger(payload.characters) || payload.characters < 1 || payload.characters > 100000)) {
    throw new TypeError("playback metadata requires a character count from 1 to 100000");
  }
  if (type === "voice.playback.stopped" &&
      !["barge-in", "complete-or-cancelled"].includes(payload.reason)) {
    throw new TypeError("playback stop reason is invalid");
  }
  if (type === "voice.error" && (typeof payload.code !== "string" || !/^[A-Z0-9._:-]{1,64}$/.test(payload.code))) {
    throw new TypeError("voice error must use a compact error code");
  }
}

async function sha256(text, cryptoProvider = globalThis.crypto) {
  if (!cryptoProvider?.subtle || typeof TextEncoder === "undefined") throw new Error("Web Crypto SHA-256 is required; refusing unhashed event writes");
  const digest = await cryptoProvider.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, "0")).join("");
}

class VoiceEventLedger {
  constructor({ actor = "voice", cryptoProvider = globalThis.crypto, maxEvents = 10000 } = {}) {
    if (typeof actor !== "string" || !/^[a-zA-Z0-9._:-]{1,96}$/.test(actor)) throw new TypeError("actor must be a 1-96 character identifier");
    if (!Number.isInteger(maxEvents) || maxEvents < 1 || maxEvents > 100000) throw new RangeError("maxEvents must be an integer from 1 to 100000");
    this.actor = actor;
    this.cryptoProvider = cryptoProvider;
    this.maxEvents = maxEvents;
    this.events = [];
    this.writeQueue = Promise.resolve();
  }

  append(type, payload = {}, options = {}) {
    const operation = this.writeQueue.then(() => this._append(type, payload, options));
    this.writeQueue = operation.catch(() => {});
    return operation;
  }

  async _append(type, payload = {}, { at = new Date().toISOString(), actor = this.actor } = {}) {
    if (!ALLOWED_TYPES.has(type)) throw new TypeError(`Unsupported voice event type: ${type}`);
    if (typeof actor !== "string" || !actor.trim() || actor.length > 96) throw new TypeError("actor must be a non-empty string of at most 96 characters");
    if (!Number.isFinite(Date.parse(at)) || new Date(at).toISOString() !== at) throw new TypeError("at must be a canonical ISO-8601 timestamp");
    assertEventPayload(type, payload);
    if (this.events.length >= this.maxEvents) throw new RangeError("voice event ledger capacity reached; export or rotate the ledger before continuing");
    const previous = this.events[this.events.length - 1];
    const unsigned = {
      contract: CONTRACT,
      sequence: this.events.length + 1,
      type,
      actor,
      at,
      previousHash: previous?.hash || ZERO_HASH,
      payload: JSON.parse(JSON.stringify(payload))
    };
    const event = Object.freeze({ ...unsigned, hash: await sha256(canonical(unsigned), this.cryptoProvider) });
    this.events.push(event);
    return event;
  }

  async verify(events = this.events) {
    if (!Array.isArray(events)) return { valid: false, index: 0, reason: "events must be an array" };
    let previousHash = ZERO_HASH;
    for (let i = 0; i < events.length; i++) {
      const event = events[i];
      const expectedKeys = ["actor", "at", "contract", "hash", "payload", "previousHash", "sequence", "type"];
      if (!event || Object.keys(event).sort().join(",") !== expectedKeys.join(",") ||
          event.contract !== CONTRACT || event.sequence !== i + 1 ||
          event.previousHash !== previousHash || !ALLOWED_TYPES.has(event.type) ||
          typeof event.actor !== "string" || !/^[a-zA-Z0-9._:-]{1,96}$/.test(event.actor) ||
          !Number.isFinite(Date.parse(event.at)) || new Date(event.at).toISOString() !== event.at) {
        return { valid: false, index: i, reason: "event shape, contract, sequence, type, actor, timestamp, or previous hash mismatch" };
      }
      try {
        assertEventPayload(event.type, event.payload);
        const { hash, ...unsigned } = event;
        const expected = await sha256(canonical(unsigned), this.cryptoProvider);
        if (hash !== expected) return { valid: false, index: i, reason: "event hash mismatch" };
      } catch (error) {
        return { valid: false, index: i, reason: error.message };
      }
      previousHash = event.hash;
    }
    return { valid: true, count: events.length, head: previousHash };
  }

  snapshot() { return this.events.map(event => JSON.parse(JSON.stringify(event))); }
  export() { return JSON.stringify({ contract: CONTRACT, events: this.snapshot() }, null, 2); }

  async replay(serialized) {
    const parsed = typeof serialized === "string" ? JSON.parse(serialized) : serialized;
    if (!parsed || parsed.contract !== CONTRACT || !Array.isArray(parsed.events)) throw new TypeError("Invalid heavenzfire.event.v1 ledger envelope");
    const result = await this.verify(parsed.events);
    if (!result.valid) throw new Error(`Refusing to replay invalid voice ledger at index ${result.index}: ${result.reason}`);
    return parsed.events.map(event => JSON.parse(JSON.stringify(event)));
  }
}

module.exports = { CONTRACT, ZERO_HASH, VoiceEventLedger, canonical, assertSafe, assertEventPayload };
