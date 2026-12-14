'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { EVENT_SCHEMA, eventDigest, sha256, verifyLedger, DECISION } = require('../src/assurance/verifier');

const ids = {
  event: '11111111-1111-4111-8111-111111111111',
  session: '22222222-2222-4222-8222-222222222222',
  correlation: '33333333-3333-4333-8333-333333333333'
};

function makeEvent(overrides = {}) {
  const event = {
    schema: EVENT_SCHEMA,
    event_id: ids.event,
    stream_id: 'session:test',
    sequence: 1,
    logical_clock: { node_id: 'node-a', counter: 1 },
    session_id: ids.session,
    producer: { component_id: 'uf.test', instance_id: 'test-1', version: '1.0.0' },
    type: 'verifier.test.created',
    aggregate: { type: 'test', id: 'aggregate-1', revision: 0 },
    correlation_id: ids.correlation,
    classification: 'internal',
    payload: { ok: true },
    ...overrides
  };
  event.event_hash = eventDigest(event);
  return event;
}

const trusted = { verifyProducer: () => true };
const run = (events, options = trusted) => verifyLedger(events, options);

test('allows a structurally valid, hashed, trusted single-event ledger', () => {
  const result = run([makeEvent()]);
  assert.equal(result.decision, DECISION.ALLOW);
  assert.equal(result.checked_events, 1);
});

test('denies a tampered event payload', () => {
  const event = makeEvent();
  event.payload.ok = false;
  assert.equal(run([event]).outcome, 'DENY');
  assert.ok(run([event]).findings.some((f) => f.code === 'EVENT_HASH_MISMATCH'));
});

test('denies duplicate event IDs', () => {
  const first = makeEvent();
  const second = makeEvent({ sequence: 2, logical_clock: { node_id: 'node-a', counter: 2 } });
  second.event_hash = eventDigest(second);
  assert.ok(run([first, second]).findings.some((f) => f.code === 'DUPLICATE_EVENT_ID'));
});

test('denies a sequence gap', () => {
  const event = makeEvent({ sequence: 2 });
  event.event_hash = eventDigest(event);
  assert.ok(run([event]).findings.some((f) => f.code === 'SEQUENCE_DISCONTINUITY'));
});

test('denies logical clock regression', () => {
  const first = makeEvent();
  const second = makeEvent({
    event_id: '44444444-4444-4444-8444-444444444444',
    sequence: 2,
    logical_clock: { node_id: 'node-a', counter: 1 },
    previous_hash: first.event_hash
  });
  second.event_hash = eventDigest(second);
  assert.ok(run([first, second]).findings.some((f) => f.code === 'LOGICAL_CLOCK_REGRESSION'));
});

test('denies a broken hash chain', () => {
  const first = makeEvent();
  const second = makeEvent({
    event_id: '44444444-4444-4444-8444-444444444444',
    sequence: 2,
    logical_clock: { node_id: 'node-a', counter: 2 },
    previous_hash: 'a'.repeat(64)
  });
  second.event_hash = eventDigest(second);
  assert.ok(run([first, second]).findings.some((f) => f.code === 'HASH_CHAIN_BROKEN'));
});

test('abstains when producer trust cannot be checked', () => {
  assert.equal(verifyLedger([makeEvent()]).outcome, 'ABSTAIN');
});

test('denies an explicitly untrusted producer', () => {
  const result = run([makeEvent()], { verifyProducer: () => false });
  assert.equal(result.outcome, 'DENY');
  assert.ok(result.findings.some((f) => f.code === 'PRODUCER_UNTRUSTED'));
});

test('abstains when referenced evidence cannot be resolved', () => {
  const bytes = Buffer.from('independent evidence');
  const event = makeEvent({ evidence_refs: [{ sha256: sha256(bytes), media_type: 'text/plain', byte_length: bytes.length }] });
  event.event_hash = eventDigest(event);
  const result = run([event]);
  assert.equal(result.outcome, 'ABSTAIN');
  assert.ok(result.findings.some((f) => f.code === 'EVIDENCE_RESOLVER_UNAVAILABLE'));
});

test('verifies evidence bytes and byte length independently', () => {
  const bytes = Buffer.from('independent evidence');
  const event = makeEvent({ evidence_refs: [{ sha256: sha256(bytes), media_type: 'text/plain', byte_length: bytes.length }] });
  event.event_hash = eventDigest(event);
  const result = run([event], { ...trusted, resolveEvidence: () => bytes });
  assert.equal(result.outcome, 'ALLOW');
  assert.equal(result.checked_evidence, 1);
});

test('denies evidence whose bytes do not match the claimed digest', () => {
  const bytes = Buffer.from('claimed evidence');
  const event = makeEvent({ evidence_refs: [{ sha256: sha256(bytes), media_type: 'text/plain' }] });
  event.event_hash = eventDigest(event);
  const result = run([event], { ...trusted, resolveEvidence: () => Buffer.from('tampered evidence') });
  assert.equal(result.outcome, 'DENY');
  assert.ok(result.findings.some((f) => f.code === 'EVIDENCE_HASH_MISMATCH'));
});

test('rejects unknown event schema versions', () => {
  const event = makeEvent({ schema: 'heavenzfire.event.v2' });
  event.event_hash = eventDigest(event);
  assert.equal(run([event]).outcome, 'DENY');
});

test('maintains independent hash chains and sequences per stream', () => {
  const firstA = makeEvent();
  const firstB = makeEvent({
    event_id: '55555555-5555-4555-8555-555555555555',
    stream_id: 'session:other',
    logical_clock: { node_id: 'node-b', counter: 1 }
  });
  const secondA = makeEvent({
    event_id: '44444444-4444-4444-8444-444444444444',
    sequence: 2,
    logical_clock: { node_id: 'node-a', counter: 2 },
    previous_hash: firstA.event_hash
  });
  secondA.event_hash = eventDigest(secondA);
  const result = run([firstA, firstB, secondA]);
  assert.equal(result.outcome, 'ALLOW');
});

test('denies unknown envelope properties', () => {
  const event = makeEvent({ unrecognized: true });
  event.event_hash = eventDigest(event);
  assert.ok(run([event]).findings.some((f) => f.code === 'UNKNOWN_PROPERTY'));
});

test('abstains instead of crashing when a trust adapter throws', () => {
  const result = run([makeEvent()], { verifyProducer: () => { throw new Error('trust store offline'); } });
  assert.equal(result.outcome, 'ABSTAIN');
  assert.ok(result.findings.some((f) => f.code === 'PRODUCER_TRUST_ERROR'));
});

test('abstains instead of crashing when an evidence adapter throws', () => {
  const bytes = Buffer.from('independent evidence');
  const event = makeEvent({ evidence_refs: [{ sha256: sha256(bytes), media_type: 'text/plain' }] });
  event.event_hash = eventDigest(event);
  const result = run([event], { ...trusted, resolveEvidence: () => { throw new Error('store offline'); } });
  assert.equal(result.outcome, 'ABSTAIN');
  assert.ok(result.findings.some((f) => f.code === 'EVIDENCE_RESOLVER_ERROR'));
});
