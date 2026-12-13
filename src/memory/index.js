'use strict';
const crypto = require('node:crypto');
const GENESIS_HASH = '0'.repeat(64);
const DOMAIN = 'heavenzfire.memory.attestation.v1';
function canonical(value) {
  if (value === null || typeof value !== 'object') return JSON.stringify(value);
  if (Array.isArray(value)) return '[' + value.map(canonical).join(',') + ']';
  return '{' + Object.keys(value).sort().map(k => JSON.stringify(k) + ':' + canonical(value[k])).join(',') + '}';
}
function sha256(value) { return crypto.createHash('sha256').update(typeof value === 'string' ? value : canonical(value)).digest('hex'); }
function clone(value) { return JSON.parse(JSON.stringify(value)); }
function assert(condition, message) { if (!condition) throw new Error(message); }
function normalizeVector(vector = {}) {
  const out = {};
  for (const actor of Object.keys(vector).sort()) {
    const n = vector[actor];
    assert(typeof actor === 'string' && actor.length > 0, 'Invalid vector actor');
    assert(Number.isSafeInteger(n) && n >= 0, 'Vector counters must be non-negative safe integers');
    if (n > 0) out[actor] = n;
  }
  return out;
}
function compareVectors(a = {}, b = {}) {
  const actors = new Set([...Object.keys(a), ...Object.keys(b)]);
  let less = false, greater = false;
  for (const actor of actors) { const x = a[actor] || 0, y = b[actor] || 0; if (x < y) less = true; if (x > y) greater = true; }
  if (!less && !greater) return 'equal';
  if (less && !greater) return 'before';
  if (greater && !less) return 'after';
  return 'concurrent';
}
function recordHash(record) { const { hash, ...body } = record; return sha256(body); }
function attestationPayload(record) { return Buffer.from(DOMAIN + '\n' + record.hash, 'utf8'); }
class MemoryLedger {
  constructor({ ledgerId = crypto.randomUUID(), actorId, records = [], trustedKeys = {} } = {}) {
    assert(typeof ledgerId === 'string' && ledgerId.length > 0, 'ledgerId is required');
    assert(typeof actorId === 'string' && actorId.length > 0, 'actorId is required');
    this.ledgerId = ledgerId; this.actorId = actorId; this.records = []; this.trustedKeys = { ...trustedKeys };
    this._eventIds = new Set(); this._clock = 0; this._head = GENESIS_HASH;
    if (records.length) this.importRecords(records);
  }
  get head() { return { sequence: this.records.length, hash: this._head, logicalClock: this._clock }; }
  append({ type, payload, vectorClock, eventId = crypto.randomUUID(), timestamp = new Date().toISOString() }) {
    assert(typeof type === 'string' && type.length > 0, 'Record type is required');
    assert(typeof eventId === 'string' && eventId.length > 0, 'eventId is required');
    assert(!this._eventIds.has(eventId), 'Duplicate eventId: ' + eventId);
    assert(payload !== undefined, 'payload is required');
    const clock = Math.max(this._clock + 1, Number.isSafeInteger(vectorClock?.[this.actorId]) ? vectorClock[this.actorId] : 0);
    const vector = normalizeVector({ ...vectorClock, [this.actorId]: clock });
    const body = { schema: 'heavenzfire.memory.record.v1', ledgerId: this.ledgerId, sequence: this.records.length + 1,
      eventId, actorId: this.actorId, timestamp, logicalClock: clock, vectorClock: vector, type, payload: clone(payload), previousHash: this._head };
    const record = { ...body, hash: recordHash(body) };
    this.records.push(record); this._eventIds.add(eventId); this._clock = clock; this._head = record.hash;
    return clone(record);
  }
  attest(recordOrEventId, privateKey, keyId = this.actorId) {
    const record = typeof recordOrEventId === 'string' ? this.records.find(r => r.eventId === recordOrEventId) : recordOrEventId;
    assert(record && record.hash === recordHash(record), 'Cannot attest an invalid record');
    return { schema: 'heavenzfire.memory.attestation.v1', ledgerId: record.ledgerId, eventId: record.eventId,
      recordHash: record.hash, keyId, algorithm: 'Ed25519',
      signature: crypto.sign(null, attestationPayload(record), privateKey).toString('base64') };
  }
  verifyAttestation(attestation, publicKey) {
    try {
      if (attestation?.schema !== 'heavenzfire.memory.attestation.v1' || attestation.algorithm !== 'Ed25519' || typeof attestation.signature !== 'string') return false;
      const record = this.records.find(r => r.eventId === attestation.eventId);
      if (!record || record.ledgerId !== attestation.ledgerId || record.hash !== attestation.recordHash || record.hash !== recordHash(record)) return false;
      return crypto.verify(null, attestationPayload(record), publicKey, Buffer.from(attestation.signature, 'base64'));
    } catch { return false; }
  }
  exportBundle({ attestations = [] } = {}) {
    return { schema: 'heavenzfire.memory.bundle.v1', ledgerId: this.ledgerId, exportedAt: new Date().toISOString(),
      head: this.head, records: clone(this.records), attestations: clone(attestations) };
  }
  importRecords(records) {
    assert(Array.isArray(records), 'records must be an array');
    const staged = []; let previousHash = GENESIS_HASH, logicalClock = 0; const ids = new Set();
    for (let i = 0; i < records.length; i++) {
      const r = clone(records[i]);
      assert(r.schema === 'heavenzfire.memory.record.v1', 'Unsupported record schema at index ' + i);
      assert(r.ledgerId === this.ledgerId, 'Ledger identity mismatch at index ' + i);
      assert(r.sequence === i + 1, 'Sequence gap or reorder at index ' + i);
      assert(typeof r.eventId === 'string' && r.eventId.length > 0, 'Invalid eventId at index ' + i);
      assert(typeof r.actorId === 'string' && r.actorId.length > 0, 'Invalid actorId at index ' + i);
      assert(typeof r.type === 'string' && r.type.length > 0 && Object.hasOwn(r, 'payload'), 'Invalid record body at index ' + i);
      assert(!ids.has(r.eventId), 'Duplicate eventId at index ' + i);
      assert(r.previousHash === previousHash, 'Broken previousHash at index ' + i);
      assert(Number.isSafeInteger(r.logicalClock) && r.logicalClock > logicalClock, 'Non-monotonic logical clock at index ' + i);
      assert(r.vectorClock && r.vectorClock[r.actorId] === r.logicalClock, 'Vector clock does not include record actor clock at index ' + i);
      normalizeVector(r.vectorClock);
      assert(r.hash === recordHash(r), 'Record hash mismatch at index ' + i);
      ids.add(r.eventId); staged.push(r); previousHash = r.hash; logicalClock = r.logicalClock;
    }
    this.records = staged; this._eventIds = ids; this._head = previousHash; this._clock = logicalClock;
    return this.head;
  }
  importBundle(bundle) {
    assert(bundle?.schema === 'heavenzfire.memory.bundle.v1', 'Unsupported bundle schema');
    assert(bundle.ledgerId === this.ledgerId, 'Bundle ledger identity mismatch');
    // Validate in an isolated ledger first: a bad checkpoint must not partially replace live state.
    const staged = new MemoryLedger({ ledgerId: this.ledgerId, actorId: this.actorId });
    const head = staged.importRecords(bundle.records);
    assert(bundle.head?.hash === head.hash && bundle.head?.sequence === head.sequence &&
      bundle.head?.logicalClock === head.logicalClock, 'Bundle checkpoint does not match imported records');
    this.records = staged.records; this._eventIds = staged._eventIds;
    this._head = staged._head; this._clock = staged._clock;
    return { head, attestations: clone(bundle.attestations || []) };
  }
  createContinuityToken(privateKey, keyId = this.actorId) {
    const checkpoint = { schema: 'heavenzfire.memory.continuity.v1', ledgerId: this.ledgerId, actorId: this.actorId, ...this.head };
    const signature = crypto.sign(null, Buffer.from(DOMAIN + '\n' + canonical(checkpoint)), privateKey).toString('base64');
    return { ...checkpoint, keyId, algorithm: 'Ed25519', signature };
  }
  static verifyContinuityToken(token, publicKey) {
    try {
      if (token?.schema !== 'heavenzfire.memory.continuity.v1' || token.algorithm !== 'Ed25519') return false;
      const { keyId, algorithm, signature, ...checkpoint } = token;
      return crypto.verify(null, Buffer.from(DOMAIN + '\n' + canonical(checkpoint)), publicKey, Buffer.from(signature, 'base64'));
    } catch { return false; }
  }
  verifyBundleContinuity(bundle, token, publicKey) {
    if (!MemoryLedger.verifyContinuityToken(token, publicKey)) return false;
    return bundle?.schema === 'heavenzfire.memory.bundle.v1' &&
      bundle.ledgerId === token.ledgerId &&
      bundle.head?.sequence === token.sequence &&
      bundle.head?.hash === token.hash &&
      bundle.head?.logicalClock === token.logicalClock;
  }
  static resolveConflict(left, right) {
    assert(left && right && left.eventId !== right.eventId, 'Two distinct records are required');
    const relation = compareVectors(left.vectorClock, right.vectorClock);
    if (relation === 'before') return { status: 'resolved', winner: clone(right), loser: clone(left), relation, policy: 'causal-dominance' };
    if (relation === 'after') return { status: 'resolved', winner: clone(left), loser: clone(right), relation, policy: 'causal-dominance' };
    if (relation === 'equal') {
      const winner = left.hash.localeCompare(right.hash) <= 0 ? left : right;
      return { status: 'resolved', winner: clone(winner), loser: clone(winner === left ? right : left), relation, policy: 'stable-hash-tiebreak' };
    }
    const ordered = [left, right].sort((a, b) => String(a.actorId).localeCompare(String(b.actorId)) ||
      String(a.eventId).localeCompare(String(b.eventId)) || String(a.hash).localeCompare(String(b.hash)));
    return { status: 'concurrent', candidates: ordered.map(clone), relation, policy: 'preserve-both-require-merge' };
  }
  replay(handler, { fromSequence = 1 } = {}) {
    assert(typeof handler === 'function', 'Replay handler must be a function');
    assert(Number.isSafeInteger(fromSequence) && fromSequence >= 1, 'fromSequence must be >= 1');
    const results = [];
    for (const record of this.records) if (record.sequence >= fromSequence) results.push(handler(clone(record)));
    return results;
  }
}
module.exports = { MemoryLedger, compareVectors, canonical, sha256, GENESIS_HASH };
