'use strict';

const { canonicalize, sha256Canonical, eventDigest, verifyEventStream } = require('../src/reproducibility/canonical-json.cjs');

function makeEvent(overrides = {}) {
  const event = {
    schema: 'heavenzfire.event.v1',
    event_id: '00000000-0000-4000-8000-000000000001',
    stream_id: 'test-stream',
    sequence: 1,
    logical_clock: { node_id: 'test-node', counter: 1 },
    session_id: '00000000-0000-4000-8000-000000000002',
    producer: { component_id: 'test', instance_id: 'test-1', version: '1.0.0' },
    type: 'test.event.created',
    aggregate: { type: 'test', id: 'one', revision: 0 },
    correlation_id: '00000000-0000-4000-8000-000000000003',
    classification: 'public',
    payload: { answer: 42 }
  };
  Object.assign(event, overrides);
  event.event_hash = eventDigest(event);
  return event;
}

describe('canonical JSON', () => {
  test('sorts object keys recursively independent of insertion order', () => {
    expect(canonicalize({ z: 1, a: { y: 2, b: 3 } })).toBe('{"a":{"b":3,"y":2},"z":1}');
    expect(sha256Canonical({ z: 1, a: 2 })).toBe(sha256Canonical({ a: 2, z: 1 }));
  });
  test('normalizes negative zero and rejects non-finite numbers', () => {
    expect(canonicalize(-0)).toBe('0');
    expect(() => canonicalize(Number.NaN)).toThrow(/Non-finite/);
    expect(() => canonicalize(Infinity)).toThrow(/Non-finite/);
  });
  test('rejects undefined, sparse arrays, circular values and non-plain objects', () => {
    expect(() => canonicalize({ x: undefined })).toThrow(/Undefined/);
    expect(() => canonicalize(new Array(2))).toThrow(/Sparse/);
    const circular = {}; circular.self = circular;
    expect(() => canonicalize(circular)).toThrow(/Circular/);
    expect(() => canonicalize(new Date())).toThrow(/Non-plain/);
  });
});

describe('event stream verification', () => {
  test('accepts a correctly hashed single-event stream', () => {
    expect(verifyEventStream([makeEvent()])).toEqual({ valid: true, errors: [] });
  });
  test('accepts a correctly chained second event', () => {
    const first = makeEvent();
    const second = makeEvent({
      event_id: '00000000-0000-4000-8000-000000000004',
      sequence: 2,
      logical_clock: { node_id: 'test-node', counter: 2 },
      previous_hash: first.event_hash,
      payload: { answer: 43 }
    });
    second.event_hash = eventDigest(second);
    expect(verifyEventStream([first, second]).valid).toBe(true);
  });
  test('rejects a modified payload and invalid digest', () => {
    const event = makeEvent(); event.payload.answer = 99;
    expect(verifyEventStream([event]).valid).toBe(false);
  });
  test('rejects duplicate event IDs and sequence gaps', () => {
    const first = makeEvent();
    const second = makeEvent({
      sequence: 3,
      logical_clock: { node_id: 'test-node', counter: 3 },
      event_id: first.event_id,
      payload: { answer: 43 }
    });
    second.event_hash = eventDigest(second);
    const result = verifyEventStream([first, second]);
    expect(result.valid).toBe(false);
    expect(result.errors.join(' ')).toMatch(/duplicate event_id/);
    expect(result.errors.join(' ')).toMatch(/expected sequence 2/);
  });
  test('rejects a broken previous-hash link', () => {
    const first = makeEvent();
    const second = makeEvent({
      event_id: '00000000-0000-4000-8000-000000000005',
      sequence: 2,
      logical_clock: { node_id: 'test-node', counter: 2 },
      previous_hash: '0'.repeat(64),
      payload: { answer: 43 }
    });
    second.event_hash = eventDigest(second);
    expect(verifyEventStream([first, second]).errors.join(' ')).toMatch(/previous_hash/);
  });
});
