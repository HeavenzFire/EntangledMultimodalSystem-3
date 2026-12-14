'use strict';

const { createHash } = require('node:crypto');

function canonicalize(value) {
  const seen = new Set();
  function encode(input, path) {
    if (input === null) return 'null';
    if (typeof input === 'string' || typeof input === 'boolean') return JSON.stringify(input);
    if (typeof input === 'number') {
      if (!Number.isFinite(input)) throw new TypeError('Non-finite number at ' + path);
      return JSON.stringify(Object.is(input, -0) ? 0 : input);
    }
    if (typeof input !== 'object') throw new TypeError('Non-JSON value at ' + path);
    if (seen.has(input)) throw new TypeError('Circular reference at ' + path);
    seen.add(input);
    let result;
    if (Array.isArray(input)) {
      for (let i = 0; i < input.length; i += 1) {
        if (!Object.prototype.hasOwnProperty.call(input, i)) throw new TypeError('Sparse array at ' + path);
      }
      result = '[' + input.map((item, i) => encode(item, path + '[' + i + ']')).join(',') + ']';
    } else {
      const prototype = Object.getPrototypeOf(input);
      if (prototype !== Object.prototype && prototype !== null) throw new TypeError('Non-plain object at ' + path);
      const keys = Object.keys(input).sort();
      result = '{' + keys.map((key) => {
        if (input[key] === undefined) throw new TypeError('Undefined value at ' + path + '.' + key);
        return JSON.stringify(key) + ':' + encode(input[key], path + '.' + key);
      }).join(',') + '}';
    }
    seen.delete(input);
    return result;
  }
  return encode(value, '$');
}

function sha256Canonical(value) {
  return createHash('sha256').update(canonicalize(value), 'utf8').digest('hex');
}

function eventDigest(event) {
  if (!event || typeof event !== 'object' || Array.isArray(event)) throw new TypeError('Event must be an object');
  const { event_hash: ignored, ...body } = event;
  return sha256Canonical(body);
}

function verifyEventStream(events, options = {}) {
  const errors = [];
  const ids = new Set();
  const previousByStream = new Map();
  const expectedStart = options.expectedStartSequence ?? 1;
  if (!Array.isArray(events)) throw new TypeError('Events must be an array');

  for (let index = 0; index < events.length; index += 1) {
    const event = events[index];
    const label = 'events[' + index + ']';
    if (!event || typeof event !== 'object' || Array.isArray(event)) {
      errors.push(label + ': event must be an object');
      continue;
    }
    if (typeof event.event_id !== 'string' || event.event_id.length === 0) errors.push(label + ': missing event_id');
    else if (ids.has(event.event_id)) errors.push(label + ': duplicate event_id ' + event.event_id);
    else ids.add(event.event_id);

    if (typeof event.stream_id !== 'string' || event.stream_id.length === 0) {
      errors.push(label + ': missing stream_id');
      continue;
    }
    const previous = previousByStream.get(event.stream_id);
    const expectedSequence = previous ? previous.sequence + 1 : expectedStart;
    if (event.sequence !== expectedSequence) errors.push(label + ': expected sequence ' + expectedSequence + ', received ' + event.sequence);
    if (previous) {
      if (event.previous_hash !== previous.event_hash) errors.push(label + ': previous_hash does not match prior event_hash');
    } else if (event.previous_hash !== undefined) {
      errors.push(label + ': first event in stream must omit previous_hash');
    }
    let calculated;
    try { calculated = eventDigest(event); }
    catch (error) {
      errors.push(label + ': cannot canonicalize event: ' + error.message);
      continue;
    }
    if (typeof event.event_hash !== 'string' || event.event_hash !== calculated) errors.push(label + ': event_hash mismatch');
    previousByStream.set(event.stream_id, { sequence: event.sequence, event_hash: event.event_hash });
  }
  return { valid: errors.length === 0, errors };
}

module.exports = { canonicalize, sha256Canonical, eventDigest, verifyEventStream };
