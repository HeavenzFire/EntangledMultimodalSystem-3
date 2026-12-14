import { createHash, randomUUID } from 'node:crypto';
import { mkdir, open, readFile } from 'node:fs/promises';
import { dirname } from 'node:path';

export const GENESIS_HASH = '0'.repeat(64);
export const EVENT_TYPES = Object.freeze(['PROPOSE', 'ATTEST', 'CHALLENGE', 'COMMIT', 'RECOVER']);
export class LedgerError extends Error {
  constructor(code, message) { super(message); this.name = 'LedgerError'; this.code = code; }
}
function canonicalValue(value, ancestors) {
  if (value === null || typeof value === 'string' || typeof value === 'boolean') return JSON.stringify(value);
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) throw new LedgerError('NON_CANONICAL_VALUE', 'Canonical JSON rejects non-finite numbers.');
    return JSON.stringify(value);
  }
  if (typeof value !== 'object') throw new LedgerError('NON_CANONICAL_VALUE', 'Canonical JSON accepts only JSON-compatible values.');
  if (ancestors.has(value)) throw new LedgerError('NON_CANONICAL_VALUE', 'Canonical JSON rejects cyclic values.');
  const prototype = Object.getPrototypeOf(value);
  if (!Array.isArray(value) && prototype !== Object.prototype && prototype !== null) {
    throw new LedgerError('NON_CANONICAL_VALUE', 'Canonical JSON accepts only plain objects and arrays.');
  }
  if (Array.isArray(value) && Object.keys(value).length !== value.length) {
    throw new LedgerError('NON_CANONICAL_VALUE', 'Canonical JSON rejects sparse arrays and extra array properties.');
  }
  ancestors.add(value);
  try {
    if (Array.isArray(value)) return '[' + value.map(item => canonicalValue(item, ancestors)).join(',') + ']';
    return '{' + Object.keys(value).sort().map(key => {
      if (value[key] === undefined) throw new LedgerError('NON_CANONICAL_VALUE', 'Canonical JSON rejects undefined object values.');
      return JSON.stringify(key) + ':' + canonicalValue(value[key], ancestors);
    }).join(',') + '}';
  } finally {
    ancestors.delete(value);
  }
}
export function canonical(value) { return canonicalValue(value, new WeakSet()); }
export function sha256(value) { return createHash('sha256').update(typeof value === 'string' ? value : canonical(value)).digest('hex'); }
const required = (v, k) => { if (v === undefined || v === null || v === '') throw new LedgerError('MISSING_FIELD', 'Missing required field: ' + k); };
export function makeEvent({ type, attemptId, actor, payload = {}, logicalTime, eventId = randomUUID(), previousHash = GENESIS_HASH, sequence = 0 }) {
  const body = { version: 1, eventId, type, attemptId, actor, logicalTime, sequence, previousHash, payload };
  return Object.freeze({ ...body, hash: sha256(body) });
}
export class MemoryStore {
  #lines = [];
  async append(event) { this.#lines.push(canonical(event)); }
  async readAll() { return this.#lines.join('\n') + (this.#lines.length ? '\n' : ''); }
}
// Single-writer JSONL store. Torn tails fail closed and are preserved for forensics.
export class FileStore {
  constructor(path) { this.path = path; }
  async append(event) {
    await mkdir(dirname(this.path), { recursive: true });
    const handle = await open(this.path, 'a');
    try { await handle.writeFile(canonical(event) + '\n', 'utf8'); await handle.sync(); }
    finally { await handle.close(); }
  }
  async readAll() { try { return await readFile(this.path, 'utf8'); } catch (e) { if (e.code === 'ENOENT') return ''; throw e; } }
}
export class HashChainedLedger {
  constructor(store = new MemoryStore()) { this.store = store; this.events = []; this.eventIds = new Set(); this.logicalTime = 0; this.head = GENESIS_HASH; this.loaded = false; }
  async load() {
    if (this.loaded) return this;
    const raw = await this.store.readAll();
    if (!raw) { this.loaded = true; return this; }
    if (!raw.endsWith('\n')) throw new LedgerError('TORN_TAIL', 'Incomplete final record; preserve it for forensic recovery.');
    // Stage and verify the complete candidate before mutating live in-memory state.
    const loadedEvents = [];
    for (const line of raw.trimEnd().split('\n')) {
      let event; try { event = JSON.parse(line); } catch { throw new LedgerError('INVALID_JSON', 'Malformed ledger JSON.'); }
      loadedEvents.push(event);
    }
    const verified = verifyLedger(loadedEvents);
    this.events = loadedEvents;
    this.eventIds = new Set(loadedEvents.map(event => event.eventId));
    this.head = verified.headHash;
    this.logicalTime = verified.logicalTime;
    this.loaded = true;
    return this;
  }
  #validateIntegrity(event) {
    const { hash, ...body } = event;
    if (event.sequence !== this.events.length) throw new LedgerError('STALE_SEQUENCE', 'Sequence is not contiguous.');
    if (event.previousHash !== this.head) throw new LedgerError('CHAIN_MISMATCH', 'Previous hash does not match ledger head.');
    if (hash !== sha256(body)) throw new LedgerError('HASH_MISMATCH', 'Event hash verification failed.');
    if (!EVENT_TYPES.includes(event.type)) throw new LedgerError('UNKNOWN_EVENT', 'Unknown event type.');
    if (!Number.isSafeInteger(event.logicalTime) || event.logicalTime <= this.logicalTime) throw new LedgerError('STALE_CLOCK', 'Logical clock must increase.');
    required(event.eventId, 'eventId'); required(event.actor, 'actor'); required(event.attemptId, 'attemptId');
    if (this.eventIds.has(event.eventId)) throw new LedgerError('DUPLICATE_EVENT', 'Duplicate event ID.');
  }
  async append({ type, attemptId, actor, payload = {}, observedTime = 0, eventId = randomUUID() }) {
    await this.load(); // Restore and validate an existing durable history before extending it.
    required(type, 'type'); required(attemptId, 'attemptId'); required(actor, 'actor');
    if (!EVENT_TYPES.includes(type)) throw new LedgerError('UNKNOWN_EVENT', 'Unsupported event type: ' + type);
    if (this.eventIds.has(eventId)) throw new LedgerError('DUPLICATE_EVENT', 'Event ID already exists: ' + eventId);
    const logicalTime = Math.max(this.logicalTime + 1, Number.isSafeInteger(observedTime) ? observedTime : 0);
    const event = makeEvent({ type, attemptId, actor, payload, logicalTime, eventId, previousHash: this.head, sequence: this.events.length });
    replayEvents([...this.events, event]); // Reject invalid transitions before durable append.
    await this.store.append(event);
    this.events.push(event); this.eventIds.add(eventId); this.head = event.hash; this.logicalTime = logicalTime;
    return event;
  }
  replay() { return replayEvents(this.events); }
}
export function replayEvents(events) {
  if (!Array.isArray(events)) throw new LedgerError('INVALID_EVENTS', 'Replay input must be an event array.');
  const state = new Map();
  const eventIds = new Set();
  let previousLogicalTime = 0;
  for (let i = 0; i < events.length; i++) {
    const e = events[i];
    if (!e || typeof e !== 'object' || Array.isArray(e)) throw new LedgerError('INVALID_EVENT', 'Event must be an object at sequence ' + i);
    const { hash, ...body } = e;
    if (e.version !== 1) throw new LedgerError('UNSUPPORTED_VERSION', 'Unsupported event version at sequence ' + i);
    required(e.eventId, 'eventId'); required(e.actor, 'actor'); required(e.attemptId, 'attemptId');
    if (eventIds.has(e.eventId)) throw new LedgerError('DUPLICATE_EVENT', 'Duplicate event ID at sequence ' + i);
    if (!EVENT_TYPES.includes(e.type)) throw new LedgerError('UNKNOWN_EVENT', 'Unknown event type at sequence ' + i);
    if (!Number.isSafeInteger(e.logicalTime) || e.logicalTime <= previousLogicalTime) throw new LedgerError('STALE_CLOCK', 'Logical clock must increase at sequence ' + i);
    if (e.sequence !== i || e.previousHash !== (i ? events[i - 1].hash : GENESIS_HASH) || hash !== sha256(body)) throw new LedgerError('REPLAY_TAMPER', 'Integrity failure at sequence ' + i);
    eventIds.add(e.eventId);
    previousLogicalTime = e.logicalTime;
    const s = state.get(e.attemptId);
    switch (e.type) {
      case 'PROPOSE':
        if (s && s.status !== 'RECOVERED') throw new LedgerError('DUPLICATE_ATTEMPT', 'Attempt IDs are single-use.');
        required(e.payload.invariant, 'payload.invariant'); required(e.payload.proposalDigest, 'payload.proposalDigest');
        state.set(e.attemptId, { ...(s?.status === 'RECOVERED' ? { recoveredFrom: s.recoveredFrom, recoveryActor: s.recoveryActor } : {}), status: 'PROPOSED', proposer: e.actor, invariant: e.payload.invariant, proposalDigest: e.payload.proposalDigest, verifier: null, coordinator: null, challenges: [] }); break;
      case 'ATTEST':
        if (!s || s.status !== 'PROPOSED') throw new LedgerError('STALE_OR_MISSING', 'Attestation requires a live proposal.');
        if (e.actor === s.proposer) throw new LedgerError('SELF_APPROVAL', 'Proposer cannot attest own proposal.');
        required(e.payload.proposalDigest, 'payload.proposalDigest');
        if (e.payload.proposalDigest !== s.proposalDigest || e.payload.invariant !== s.invariant) throw new LedgerError('ATTESTATION_MISMATCH', 'Attestation does not bind to exact proposal.');
        s.status = 'ATTESTED'; s.verifier = e.actor; s.attestationDigest = e.payload.attestationDigest ?? sha256({ actor: e.actor, proposalDigest: s.proposalDigest, invariant: s.invariant }); break;
      case 'CHALLENGE':
        if (!s || !['PROPOSED', 'ATTESTED'].includes(s.status)) throw new LedgerError('STALE_OR_MISSING', 'Challenge requires an uncommitted attempt.');
        required(e.payload.reason, 'payload.reason');
        s.challenges.push({ actor: e.actor, reason: e.payload.reason, evidenceDigest: e.payload.evidenceDigest ?? null }); s.status = 'CHALLENGED'; break;
      case 'COMMIT':
        if (!s || s.status !== 'ATTESTED') throw new LedgerError('MISSING_ATTESTATION', 'Commit requires attestation and no unresolved challenge.');
        if (e.actor === s.proposer || e.actor === s.verifier) throw new LedgerError('ROLE_SEPARATION', 'Coordinator must differ from proposer and verifier.');
        required(e.payload.stateDigest, 'payload.stateDigest');
        if (e.payload.proposalDigest !== s.proposalDigest || e.payload.attestationDigest !== s.attestationDigest) throw new LedgerError('COMMIT_BINDING_MISMATCH', 'Commit does not bind to exact proposal and attestation.');
        s.status = 'COMMITTED'; s.coordinator = e.actor; s.stateDigest = e.payload.stateDigest; s.commitEventId = e.eventId; break;
      case 'RECOVER':
        if (!s) throw new LedgerError('MISSING_FAILED_ATTEMPT', 'Recovery must reference an existing failed attempt.');
        if (s.status === 'COMMITTED') throw new LedgerError('RECOVER_COMMITTED', 'Committed attempts cannot be recovered.');
        if (!['CHALLENGED', 'PROPOSED', 'ATTESTED'].includes(s.status)) throw new LedgerError('RECOVER_INVALID', 'Attempt is not retryable.');
        required(e.payload.reason, 'payload.reason');
        required(e.payload.newAttemptId, 'payload.newAttemptId');
        if (e.payload.newAttemptId === e.attemptId || state.has(e.payload.newAttemptId)) throw new LedgerError('ATTEMPT_ID_REUSE', 'Recovery requires a fresh attempt ID.');
        state.set(e.payload.newAttemptId, { status: 'RECOVERED', recoveredFrom: e.attemptId, recoveryActor: e.actor }); break;
      default: throw new LedgerError('UNKNOWN_EVENT', 'Unsupported event type: ' + e.type);
    }
  }
  return state;
}
export class LedgerCoordinator {
  constructor(ledger) { this.ledger = ledger; }
  propose({ attemptId = randomUUID(), proposer, invariant, evidence, observedTime }) {
    required(proposer, 'proposer'); required(invariant, 'invariant'); required(evidence, 'evidence');
    const proposalDigest = sha256({ attemptId, invariant, evidence });
    return this.ledger.append({ type: 'PROPOSE', attemptId, actor: proposer, payload: { invariant, evidence, proposalDigest }, observedTime });
  }
  attest({ attemptId, verifier, invariant, proposalDigest, attestationDigest, observedTime }) {
    const digest = attestationDigest ?? sha256({ actor: verifier, proposalDigest, invariant });
    return this.ledger.append({ type: 'ATTEST', attemptId, actor: verifier, payload: { invariant, proposalDigest, attestationDigest: digest }, observedTime });
  }
  challenge({ attemptId, challenger, reason, evidenceDigest, observedTime }) {
    return this.ledger.append({ type: 'CHALLENGE', attemptId, actor: challenger, payload: { reason, evidenceDigest }, observedTime });
  }
  commit({ attemptId, coordinator, proposalDigest, attestationDigest, stateDigest, observedTime }) {
    return this.ledger.append({ type: 'COMMIT', attemptId, actor: coordinator, payload: { proposalDigest, attestationDigest, stateDigest }, observedTime });
  }
  recover({ failedAttemptId, newAttemptId = randomUUID(), actor, reason, observedTime }) {
    required(reason, 'reason');
    return this.ledger.append({ type: 'RECOVER', attemptId: failedAttemptId, actor, payload: { newAttemptId, reason }, observedTime });
  }
}
export function verifyLedger(events) {
  const ids = new Set(); let previous = GENESIS_HASH, clock = 0;
  for (let i = 0; i < events.length; i++) {
    const e = events[i], { hash, ...body } = e;
    if (ids.has(e.eventId)) throw new LedgerError('DUPLICATE_EVENT', 'Duplicate event ID at ' + i);
    if (e.sequence !== i || e.previousHash !== previous) throw new LedgerError('CHAIN_MISMATCH', 'Chain discontinuity at ' + i);
    if (!Number.isSafeInteger(e.logicalTime) || e.logicalTime <= clock) throw new LedgerError('STALE_CLOCK', 'Clock regression at ' + i);
    if (hash !== sha256(body)) throw new LedgerError('HASH_MISMATCH', 'Tamper detected at ' + i);
    ids.add(e.eventId); previous = hash; clock = e.logicalTime;
  }
  const state = replayEvents(events);
  return Object.freeze({ valid: true, eventCount: events.length, headHash: previous, logicalTime: clock, attempts: Object.fromEntries(state) });
}
