'use strict';

const { createHash } = require('node:crypto');

const DECISION = Object.freeze({ DENY: -1, ABSTAIN: 0, ALLOW: 1 });
const EVENT_SCHEMA = 'heavenzfire.event.v1';
const SHA256_RE = /^[a-f0-9]{64}$/;
const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

function canonicalize(value) {
  if (value === null || typeof value === 'string' || typeof value === 'boolean') {
    return JSON.stringify(value);
  }
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) throw new TypeError('Non-finite numbers are not valid event data');
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) return '[' + value.map(canonicalize).join(',') + ']';
  if (typeof value === 'object') {
    const keys = Object.keys(value).sort();
    return '{' + keys.map((key) => JSON.stringify(key) + ':' + canonicalize(value[key])).join(',') + '}';
  }
  throw new TypeError('Event data must contain only JSON values');
}

function sha256(value) {
  const bytes = Buffer.isBuffer(value) ? value : Buffer.from(String(value), 'utf8');
  return createHash('sha256').update(bytes).digest('hex');
}

function eventDigest(event) {
  const unsigned = { ...event };
  delete unsigned.event_hash;
  return sha256(canonicalize(unsigned));
}

function issue(code, message, decision = DECISION.DENY) {
  return { code, message, decision };
}

function validateEnvelope(event, index) {
  const errors = [];
  const required = [
    'schema', 'event_id', 'stream_id', 'sequence', 'logical_clock',
    'session_id', 'producer', 'type', 'aggregate', 'correlation_id',
    'classification', 'payload'
  ];
  if (!event || typeof event !== 'object' || Array.isArray(event)) {
    return [issue('ENVELOPE_NOT_OBJECT', `Event ${index} must be an object`)];
  }
  const allowed = new Set([...required, 'occurred_at', 'causation_id', 'trace', 'consent_refs', 'capability_refs', 'evidence_refs', 'previous_hash', 'event_hash']);
  for (const key of Object.keys(event)) {
    if (!allowed.has(key)) errors.push(issue('UNKNOWN_PROPERTY', `Event ${index} contains unknown property ${key}`));
  }
  for (const key of required) {
    if (!Object.prototype.hasOwnProperty.call(event, key)) {
      errors.push(issue('REQUIRED_FIELD_MISSING', `Event ${index} is missing ${key}`));
    }
  }
  if (event.schema !== EVENT_SCHEMA) errors.push(issue('SCHEMA_VERSION_INVALID', `Event ${index} must use ${EVENT_SCHEMA}`));
  for (const key of ['event_id', 'session_id', 'correlation_id']) {
    if (typeof event[key] !== 'string' || !UUID_RE.test(event[key])) {
      errors.push(issue('UUID_INVALID', `Event ${index} has an invalid ${key}`));
    }
  }
  if (typeof event.stream_id !== 'string' || event.stream_id.length < 1 || event.stream_id.length > 128) {
    errors.push(issue('STREAM_ID_INVALID', `Event ${index} has an invalid stream_id`));
  }
  if (!Number.isSafeInteger(event.sequence) || event.sequence < 1) {
    errors.push(issue('SEQUENCE_INVALID', `Event ${index} sequence must be a positive safe integer`));
  }
  const clock = event.logical_clock;
  if (clock && typeof clock === 'object' && !Array.isArray(clock)) {
    for (const key of Object.keys(clock)) if (!['node_id', 'counter'].includes(key)) errors.push(issue('UNKNOWN_PROPERTY', `Event ${index} logical_clock contains unknown property ${key}`));
  }
  if (!clock || typeof clock !== 'object' || Array.isArray(clock) ||
      typeof clock.node_id !== 'string' || !clock.node_id.length || clock.node_id.length > 128 ||
      !Number.isSafeInteger(clock.counter) || clock.counter < 1) {
    errors.push(issue('LOGICAL_CLOCK_INVALID', `Event ${index} has an invalid logical_clock`));
  }
  const producer = event.producer;
  if (producer && typeof producer === 'object' && !Array.isArray(producer)) {
    for (const key of Object.keys(producer)) if (!['component_id', 'instance_id', 'version', 'principal_id'].includes(key)) errors.push(issue('UNKNOWN_PROPERTY', `Event ${index} producer contains unknown property ${key}`));
  }
  if (!producer || typeof producer !== 'object' || Array.isArray(producer) ||
      !['component_id', 'instance_id', 'version'].every((k) => typeof producer[k] === 'string' && producer[k].length > 0) ||
      (producer.component_id && producer.component_id.length > 128) ||
      (producer.instance_id && producer.instance_id.length > 128) ||
      (producer.version && producer.version.length > 64) ||
      (producer.principal_id !== undefined && (typeof producer.principal_id !== 'string' || producer.principal_id.length > 256))) {
    errors.push(issue('PRODUCER_INVALID', `Event ${index} has an invalid producer identity envelope`));
  }
  if (typeof event.type !== 'string' || !/^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*){1,5}$/.test(event.type) || event.type.length > 160) {
    errors.push(issue('EVENT_TYPE_INVALID', `Event ${index} has an invalid type`));
  }
  const aggregate = event.aggregate;
  if (aggregate && typeof aggregate === 'object' && !Array.isArray(aggregate)) {
    for (const key of Object.keys(aggregate)) if (!['type', 'id', 'revision'].includes(key)) errors.push(issue('UNKNOWN_PROPERTY', `Event ${index} aggregate contains unknown property ${key}`));
  }
  if (!aggregate || typeof aggregate !== 'object' || Array.isArray(aggregate) ||
      typeof aggregate.type !== 'string' || !aggregate.type.length ||
      typeof aggregate.id !== 'string' || !aggregate.id.length || aggregate.type.length > 96 || aggregate.id.length > 256 ||
      !Number.isSafeInteger(aggregate.revision) || aggregate.revision < 0) {
    errors.push(issue('AGGREGATE_INVALID', `Event ${index} has an invalid aggregate`));
  }
  if (event.trace !== undefined) {
    if (!event.trace || typeof event.trace !== 'object' || Array.isArray(event.trace) ||
        typeof event.trace.trace_id !== 'string' || event.trace.trace_id.length < 16 || event.trace.trace_id.length > 64 ||
        (event.trace.span_id !== undefined && (typeof event.trace.span_id !== 'string' || event.trace.span_id.length < 8 || event.trace.span_id.length > 32)) ||
        (event.trace.parent_span_id !== undefined && (typeof event.trace.parent_span_id !== 'string' || event.trace.parent_span_id.length < 8 || event.trace.parent_span_id.length > 32)) ||
        Object.keys(event.trace).some((key) => !['trace_id', 'span_id', 'parent_span_id'].includes(key))) {
      errors.push(issue('TRACE_INVALID', `Event ${index} has an invalid trace`));
    }
  }
  for (const key of ['consent_refs', 'capability_refs']) {
    if (event[key] !== undefined && (!Array.isArray(event[key]) || event[key].length > 32 ||
        new Set(event[key]).size !== event[key].length ||
        event[key].some((value) => typeof value !== 'string' || value.length > 256))) {
      errors.push(issue('REFERENCE_LIST_INVALID', `Event ${index} has invalid ${key}`));
    }
  }
  if (!['public', 'internal', 'private', 'restricted'].includes(event.classification)) {
    errors.push(issue('CLASSIFICATION_INVALID', `Event ${index} has an invalid classification`));
  }
  if (!event.payload || typeof event.payload !== 'object' || Array.isArray(event.payload) ||
      Object.keys(event.payload).length > 128) {
    errors.push(issue('PAYLOAD_INVALID', `Event ${index} payload must be an object with at most 128 properties`));
  }
  if (event.causation_id !== undefined && (typeof event.causation_id !== 'string' || !UUID_RE.test(event.causation_id))) {
    errors.push(issue('CAUSATION_ID_INVALID', `Event ${index} has an invalid causation_id`));
  }
  if (event.occurred_at !== undefined && (typeof event.occurred_at !== 'string' || !/^\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}(?:\\.\\d+)?(?:Z|[+-]\\d{2}:\\d{2})$/.test(event.occurred_at) || Number.isNaN(Date.parse(event.occurred_at)))) {
    errors.push(issue('TIMESTAMP_INVALID', `Event ${index} occurred_at must be a date-time string`));
  }
  if (event.previous_hash !== undefined && !SHA256_RE.test(event.previous_hash)) {
    errors.push(issue('PREVIOUS_HASH_INVALID', `Event ${index} previous_hash must be lowercase SHA-256`));
  }
  if (event.event_hash !== undefined && !SHA256_RE.test(event.event_hash)) {
    errors.push(issue('EVENT_HASH_INVALID', `Event ${index} event_hash must be lowercase SHA-256`));
  }
  if (event.evidence_refs !== undefined) {
    if (!Array.isArray(event.evidence_refs) || event.evidence_refs.length > 64) {
      errors.push(issue('EVIDENCE_REFS_INVALID', `Event ${index} evidence_refs must be an array of at most 64 items`));
    } else {
      event.evidence_refs.forEach((ref, refIndex) => {
        if (!ref || typeof ref !== 'object' || Array.isArray(ref) ||
            !SHA256_RE.test(ref.sha256 || '') || typeof ref.media_type !== 'string' || ref.media_type.length > 128 ||
            (ref.byte_length !== undefined && (!Number.isSafeInteger(ref.byte_length) || ref.byte_length < 0)) ||
            (ref.locator !== undefined && (typeof ref.locator !== 'string' || ref.locator.length > 512)) ||
            Object.keys(ref).some((key) => !['sha256', 'media_type', 'byte_length', 'locator'].includes(key))) {
          errors.push(issue('EVIDENCE_REF_INVALID', `Event ${index} evidence_refs[${refIndex}] is invalid`));
        }
      });
    }
  }
  return errors;
}

/**
 * Verify an ordered ledger snapshot.
 *
 * Adapters are deliberately injected: verifyProducer(producer,event) returns
 * true/false/null; resolveEvidence(ref,event) returns bytes/string or null.
 * Missing trust/evidence adapters produce ABSTAIN, never implicit approval.
 */
function verifyLedger(events, options = {}) {
  const findings = [];
  const summary = {
    schema: EVENT_SCHEMA,
    decision: DECISION.ABSTAIN,
    outcome: 'ABSTAIN',
    checked_events: 0,
    checked_evidence: 0,
    findings
  };
  if (!Array.isArray(events)) {
    findings.push(issue('LEDGER_NOT_ARRAY', 'Ledger input must be an ordered array'));
    summary.decision = DECISION.DENY;
    summary.outcome = 'DENY';
    return summary;
  }

  const ids = new Set();
  const nextSequence = new Map();
  const logicalCounters = new Map();
  const previousEventHashes = new Map();
  let hasAbstention = false;

  for (let index = 0; index < events.length; index += 1) {
    const event = events[index];
    summary.checked_events += 1;
    const structural = validateEnvelope(event, index);
    findings.push(...structural);
    if (structural.length) continue;

    if (ids.has(event.event_id)) findings.push(issue('DUPLICATE_EVENT_ID', `Duplicate event_id at index ${index}`));
    ids.add(event.event_id);

    const expectedSequence = nextSequence.get(event.stream_id) || 1;
    if (event.sequence !== expectedSequence) {
      findings.push(issue('SEQUENCE_DISCONTINUITY', `Stream ${event.stream_id} expected sequence ${expectedSequence}, received ${event.sequence}`));
    }
    nextSequence.set(event.stream_id, event.sequence + 1);

    const priorCounter = logicalCounters.get(event.logical_clock.node_id) || 0;
    if (event.logical_clock.counter <= priorCounter) {
      findings.push(issue('LOGICAL_CLOCK_REGRESSION', `Logical clock for ${event.logical_clock.node_id} did not advance`));
    }
    logicalCounters.set(event.logical_clock.node_id, event.logical_clock.counter);

    const previousEventHash = previousEventHashes.get(event.stream_id);
    if (previousEventHash === undefined) {
      if (event.previous_hash !== undefined) findings.push(issue('GENESIS_PREVIOUS_HASH', `First event in stream ${event.stream_id} must not claim a previous_hash`));
    } else if (event.previous_hash !== previousEventHash) {
      findings.push(issue('HASH_CHAIN_BROKEN', `Event ${event.event_id} does not link to the preceding hash in stream ${event.stream_id}`));
    }

    let computedHash;
    try {
      computedHash = eventDigest(event);
    } catch (error) {
      findings.push(issue('CANONICALIZATION_FAILED', `Event ${index} cannot be canonicalized: ${error.message}`));
      continue;
    }
    if (!event.event_hash || event.event_hash !== computedHash) {
      findings.push(issue('EVENT_HASH_MISMATCH', `Event ${event.event_id} hash does not match its canonical content`));
    }
    previousEventHashes.set(event.stream_id, event.event_hash || computedHash);

    if (typeof options.verifyProducer !== 'function') {
      findings.push(issue('PRODUCER_TRUST_UNAVAILABLE', 'No producer identity trust verifier was supplied', DECISION.ABSTAIN));
      hasAbstention = true;
    } else {
      let trusted;
      try {
        trusted = options.verifyProducer(event.producer, event);
      } catch (error) {
        findings.push(issue('PRODUCER_TRUST_ERROR', `Producer trust adapter failed: ${error.message}`, DECISION.ABSTAIN));
        hasAbstention = true;
      }
      if (trusted === false) findings.push(issue('PRODUCER_UNTRUSTED', `Producer for event ${event.event_id} is not trusted`));
      else if (trusted !== true) {
        findings.push(issue('PRODUCER_TRUST_INDETERMINATE', `Producer trust for event ${event.event_id} is indeterminate`, DECISION.ABSTAIN));
        hasAbstention = true;
      }
    }

    const refs = event.evidence_refs || [];
    for (const ref of refs) {
      if (typeof options.resolveEvidence !== 'function') {
        findings.push(issue('EVIDENCE_RESOLVER_UNAVAILABLE', `Cannot independently resolve evidence ${ref.sha256}`, DECISION.ABSTAIN));
        hasAbstention = true;
        continue;
      }
      let bytes;
      try {
        bytes = options.resolveEvidence(ref, event);
      } catch (error) {
        findings.push(issue('EVIDENCE_RESOLVER_ERROR', `Evidence resolver failed: ${error.message}`, DECISION.ABSTAIN));
        hasAbstention = true;
        continue;
      }
      if (bytes === null || bytes === undefined) {
        findings.push(issue('EVIDENCE_UNAVAILABLE', `Evidence ${ref.sha256} could not be resolved`, DECISION.ABSTAIN));
        hasAbstention = true;
        continue;
      }
      if (!Buffer.isBuffer(bytes) && typeof bytes !== 'string') {
        findings.push(issue('EVIDENCE_BYTES_INVALID', `Evidence resolver returned a non-byte value for ${ref.sha256}`, DECISION.ABSTAIN));
        hasAbstention = true;
        continue;
      }
      const actualHash = sha256(Buffer.isBuffer(bytes) ? bytes : Buffer.from(bytes));
      summary.checked_evidence += 1;
      if (actualHash !== ref.sha256) findings.push(issue('EVIDENCE_HASH_MISMATCH', `Evidence bytes do not match ${ref.sha256}`));
      if (ref.byte_length !== undefined && Buffer.byteLength(bytes) !== ref.byte_length) {
        findings.push(issue('EVIDENCE_LENGTH_MISMATCH', `Evidence length does not match ${ref.sha256}`));
      }
    }
  }

  const hardFailure = findings.some((finding) => finding.decision === DECISION.DENY);
  if (hardFailure) {
    summary.decision = DECISION.DENY;
    summary.outcome = 'DENY';
  } else if (hasAbstention || findings.some((finding) => finding.decision === DECISION.ABSTAIN)) {
    summary.decision = DECISION.ABSTAIN;
    summary.outcome = 'ABSTAIN';
  } else {
    summary.decision = DECISION.ALLOW;
    summary.outcome = 'ALLOW';
  }
  return summary;
}

module.exports = { DECISION, EVENT_SCHEMA, canonicalize, sha256, eventDigest, validateEnvelope, verifyLedger };
