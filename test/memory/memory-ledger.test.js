'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { generateKeyPairSync } = require('node:crypto');
const { MemoryLedger, compareVectors } = require('../../src/memory');
const keys = () => generateKeyPairSync('ed25519');

test('append creates a verifiable monotonic hash chain', () => {
  const l = new MemoryLedger({ ledgerId: 'a', actorId: 'device-a' });
  const a = l.append({ eventId: 'e1', type: 'note', payload: { text: 'one' } });
  const b = l.append({ eventId: 'e2', type: 'note', payload: { text: 'two' } });
  assert.equal(a.sequence, 1); assert.equal(b.sequence, 2); assert.equal(b.previousHash, a.hash);
  assert.ok(b.logicalClock > a.logicalClock); assert.equal(l.head.hash, b.hash);
});
test('export/import round trip preserves records and checkpoint', () => {
  const a = new MemoryLedger({ ledgerId: 'b', actorId: 'a' });
  a.append({ eventId: 'x1', type: 'state', payload: 1 }); a.append({ eventId: 'x2', type: 'state', payload: 2 });
  const b = new MemoryLedger({ ledgerId: 'b', actorId: 'b' });
  assert.deepEqual(b.importBundle(a.exportBundle()).head, a.head); assert.deepEqual(b.records, a.records);
});
test('tampered payload is rejected', () => {
  const a = new MemoryLedger({ ledgerId: 'c', actorId: 'a' }); a.append({ eventId: 't', type: 'fact', payload: { v: 1 } });
  const bundle = a.exportBundle(); bundle.records[0].payload.v = 2;
  const b = new MemoryLedger({ ledgerId: 'c', actorId: 'b' });
  assert.throws(() => b.importBundle(bundle), /hash mismatch/);
});
test('reordering and duplicate IDs are rejected; replay is read-only', () => {
  const a = new MemoryLedger({ ledgerId: 'd', actorId: 'a' });
  a.append({ eventId: 'r1', type: 'event', payload: 1 }); a.append({ eventId: 'r2', type: 'event', payload: 2 });
  const b = new MemoryLedger({ ledgerId: 'd', actorId: 'b' });
  assert.throws(() => b.importRecords(a.records.slice().reverse()), /Sequence gap|previousHash/);
  assert.throws(() => a.append({ eventId: 'r2', type: 'event', payload: 3 }), /Duplicate eventId/);
  const seen = []; assert.deepEqual(a.replay(r => { seen.push(r.eventId); return r.sequence; }), [1, 2]);
  assert.deepEqual(seen, ['r1', 'r2']); assert.equal(a.records.length, 2);
});
test('Ed25519 record attestation verifies and rejects altered claims', () => {
  const pair = keys(), l = new MemoryLedger({ ledgerId: 'e', actorId: 'signer' });
  const r = l.append({ eventId: 'signed', type: 'approval', payload: { approved: true } });
  const att = l.attest(r, pair.privateKey); assert.equal(l.verifyAttestation(att, pair.publicKey), true);
  assert.equal(l.verifyAttestation({ ...att, recordHash: 'f'.repeat(64) }, pair.publicKey), false);
});
test('signed continuity token binds the checkpoint', () => {
  const pair = keys(), l = new MemoryLedger({ ledgerId: 'f', actorId: 'device' });
  l.append({ eventId: 'checkpoint', type: 'checkpoint', payload: true });
  const token = l.createContinuityToken(pair.privateKey);
  assert.equal(MemoryLedger.verifyContinuityToken(token, pair.publicKey), true);
  assert.equal(MemoryLedger.verifyContinuityToken({ ...token, hash: '0'.repeat(64) }, pair.publicKey), false);
});
test('signed checkpoint detects valid-prefix truncation and altered bundle heads', () => {
  const pair = keys(), source = new MemoryLedger({ ledgerId: 'g', actorId: 'source' });
  source.append({ eventId: 'one', type: 'state', payload: 1 });
  source.append({ eventId: 'two', type: 'state', payload: 2 });
  const token = source.createContinuityToken(pair.privateKey);
  const full = source.exportBundle();
  assert.equal(source.verifyBundleContinuity(full, token, pair.publicKey), true);
  const truncated = { ...full, records: full.records.slice(0, 1) };
  truncated.head = { sequence: 1, hash: truncated.records[0].hash, logicalClock: truncated.records[0].logicalClock };
  assert.equal(source.verifyBundleContinuity(truncated, token, pair.publicKey), false);
});
test('failed checkpoint import leaves existing ledger state unchanged', () => {
  const source = new MemoryLedger({ ledgerId: 'h', actorId: 'a' });
  source.append({ eventId: 'valid', type: 'state', payload: 1 });
  const target = new MemoryLedger({ ledgerId: 'h', actorId: 'b' });
  target.append({ eventId: 'local', type: 'local', payload: true });
  const before = target.head;
  const bad = source.exportBundle(); bad.head.hash = 'f'.repeat(64);
  assert.throws(() => target.importBundle(bad), /checkpoint/);
  assert.deepEqual(target.head, before, 'failed import must be atomic');
});
test('causal dominance resolves; concurrent branches are both preserved', () => {
  const old = { eventId: 'old', actorId: 'a', hash: 'a', vectorClock: { a: 1 } };
  const newer = { eventId: 'new', actorId: 'a', hash: 'b', vectorClock: { a: 2 } };
  assert.equal(MemoryLedger.resolveConflict(old, newer).winner.eventId, 'new');
  const x = { eventId: 'x', actorId: 'z', hash: 'c', vectorClock: { z: 1 } };
  const y = { eventId: 'y', actorId: 'b', hash: 'd', vectorClock: { b: 1 } };
  const conflict = MemoryLedger.resolveConflict(x, y);
  assert.equal(conflict.status, 'concurrent'); assert.equal(conflict.candidates.length, 2);
});
test('vector clocks distinguish before, after, equal, and concurrent', () => {
  assert.equal(compareVectors({ a: 1 }, { a: 2 }), 'before');
  assert.equal(compareVectors({ a: 2 }, { a: 1 }), 'after');
  assert.equal(compareVectors({ a: 1 }, { a: 1 }), 'equal');
  assert.equal(compareVectors({ a: 1 }, { b: 1 }), 'concurrent');
});
