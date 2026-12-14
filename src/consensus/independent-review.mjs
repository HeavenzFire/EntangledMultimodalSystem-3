import { createHash } from 'node:crypto';

export const REVIEW_PROTOCOL = 'HF-INDEPENDENT-CONSENSUS/1.0';
export const VERDICTS = Object.freeze({ ACCEPT: 'ACCEPT', ABSTAIN: 'ABSTAIN', REJECT: 'REJECT' });
export const REQUIRED_GATES = Object.freeze(['tests_pass', 'security_review_pass', 'evidence_complete', 'reproducible', 'fresh']);
const HASH = /^[a-f0-9]{64}$/;
const isObject = x => x !== null && typeof x === 'object' && !Array.isArray(x);
const nonBlank = x => typeof x === 'string' && x.trim().length > 0;

export function canonicalStringify(value) {
  const active = new Set();
  function visit(x) {
    if (x === null || typeof x === 'string' || typeof x === 'boolean') return JSON.stringify(x);
    if (typeof x === 'number') {
      if (!Number.isFinite(x)) throw new TypeError('Canonical data requires finite numbers');
      return JSON.stringify(Object.is(x, -0) ? 0 : x);
    }
    if (typeof x !== 'object') throw new TypeError('Canonical data must be JSON-compatible');
    if (active.has(x)) throw new TypeError('Circular canonical data is forbidden');
    active.add(x);
    let result;
    if (Array.isArray(x)) result = '[' + x.map(visit).join(',') + ']';
    else {
      const proto = Object.getPrototypeOf(x);
      if (proto !== Object.prototype && proto !== null) throw new TypeError('Canonical objects must be plain objects');
      const keys = Object.keys(x).sort();
      if (keys.some(k => ['__proto__', 'prototype', 'constructor'].includes(k))) throw new TypeError('Unsafe object key');
      result = '{' + keys.map(k => JSON.stringify(k) + ':' + visit(x[k])).join(',') + '}';
    }
    active.delete(x);
    return result;
  }
  return visit(value);
}
export function digest(value) {
  return createHash('sha256').update(typeof value === 'string' ? value : canonicalStringify(value), 'utf8').digest('hex');
}
function deepFreeze(x) {
  if (x && typeof x === 'object' && !Object.isFrozen(x)) {
    Object.freeze(x);
    for (const v of Object.values(x)) deepFreeze(v);
  }
  return x;
}
function hashBody(record, field) {
  const body = { ...record };
  delete body[field];
  return digest(body);
}
function requireHash(value, label) {
  if (typeof value !== 'string' || !HASH.test(value)) throw new TypeError(label + ' must be lowercase SHA-256');
}
function uniqueStrings(values, label) {
  if (!Array.isArray(values) || !values.length || values.some(x => !nonBlank(x)) || new Set(values).size !== values.length) {
    throw new TypeError(label + ' must contain unique non-empty strings');
  }
  return [...values];
}

export function createReviewProposal(input) {
  if (!isObject(input) || !nonBlank(input.task_id) || !nonBlank(input.proposer_id) || !isObject(input.candidate)) {
    throw new TypeError('task_id, proposer_id and candidate are required');
  }
  if (!nonBlank(input.candidate.revision)) throw new TypeError('candidate.revision is required');
  requireHash(input.candidate.sha256, 'candidate.sha256');
  if (!Array.isArray(input.claims) || !input.claims.length) throw new TypeError('At least one reviewable claim is required');
  const ids = new Set();
  const claims = input.claims.map(c => {
    if (!isObject(c) || !nonBlank(c.id) || !nonBlank(c.statement) || ids.has(c.id)) throw new TypeError('Claims require unique IDs and statements');
    ids.add(c.id);
    return { id: c.id, statement: c.statement.trim(), evidence_refs: uniqueStrings(c.evidence_refs, 'claim evidence_refs') };
  });
  const body = {
    protocol: REVIEW_PROTOCOL,
    proposal_id: input.proposal_id || 'review-proposal:' + input.task_id + ':' + input.candidate.sha256.slice(0, 16),
    task_id: input.task_id,
    proposer_id: input.proposer_id,
    candidate: { revision: input.candidate.revision, sha256: input.candidate.sha256 },
    claims,
    required_gates: [...REQUIRED_GATES],
    created_at: input.created_at || new Date().toISOString()
  };
  const proposal = { ...body, manifest_sha256: digest(body) };
  return deepFreeze(proposal);
}

export function createIndependentReview(proposal, input) {
  if (!isObject(proposal) || hashBody(proposal, 'manifest_sha256') !== proposal.manifest_sha256) throw new Error('PROPOSAL_INTEGRITY_INVALID');
  if (!isObject(input)) throw new TypeError('Review input is required');
  for (const k of ['reviewer_id', 'execution_id', 'isolation_id', 'rationale']) if (!nonBlank(input[k])) throw new TypeError(k + ' is required');
  if (input.reviewer_id === proposal.proposer_id) throw new Error('PROPOSER_CANNOT_REVIEW');
  if (!Object.values(VERDICTS).includes(input.verdict)) throw new TypeError('Unsupported review verdict');
  if (input.candidate_sha256 !== proposal.candidate.sha256) throw new Error('CANDIDATE_REVISION_MISMATCH');
  if (!Array.isArray(input.claim_results) || input.claim_results.length !== proposal.claims.length) throw new Error('EVERY_CLAIM_MUST_BE_REVIEWED');
  const expected = new Set(proposal.claims.map(c => c.id));
  const seen = new Set();
  const claim_results = input.claim_results.map(r => {
    if (!isObject(r) || !expected.has(r.claim_id) || seen.has(r.claim_id) || !Object.values(VERDICTS).includes(r.verdict) || !nonBlank(r.rationale)) {
      throw new TypeError('Invalid or duplicate claim review');
    }
    seen.add(r.claim_id);
    return { claim_id: r.claim_id, verdict: r.verdict, rationale: r.rationale, evidence_refs: uniqueStrings(r.evidence_refs, 'claim review evidence_refs') };
  });
  const gates = Object.fromEntries(REQUIRED_GATES.map(g => [g, input.gates?.[g] === true ? true : input.gates?.[g] === false ? false : null]));
  const body = {
    protocol: REVIEW_PROTOCOL, proposal_id: proposal.proposal_id, proposal_manifest_sha256: proposal.manifest_sha256,
    task_id: proposal.task_id, candidate_sha256: proposal.candidate.sha256,
    reviewer_id: input.reviewer_id, execution_id: input.execution_id, isolation_id: input.isolation_id,
    independence_attested: input.independence_attested === true, verdict: input.verdict,
    claim_results, gates,
    counterexamples: (input.counterexamples || []).map(c => {
      if (!isObject(c) || !nonBlank(c.id) || !['reproduced', 'unresolved', 'refuted'].includes(c.status) || !nonBlank(c.evidence_ref)) throw new TypeError('Invalid counterexample record');
      return { id: c.id, status: c.status, evidence_ref: c.evidence_ref, description: String(c.description || '') };
    }),
    rationale: input.rationale, evidence_refs: uniqueStrings(input.evidence_refs, 'review evidence_refs'),
    created_at: input.created_at || new Date().toISOString()
  };
  return deepFreeze({ ...body, review_sha256: digest(body) });
}

export function evaluateIndependentConsensus(proposal, reviews, options = {}) {
  if (!isObject(proposal) || hashBody(proposal, 'manifest_sha256') !== proposal.manifest_sha256) throw new Error('PROPOSAL_INTEGRITY_INVALID');
  if (!Array.isArray(reviews)) throw new TypeError('reviews must be an array');
  const required = options.required_reviewers ?? 2;
  if (!Number.isSafeInteger(required) || required < 2) throw new TypeError('At least two independent reviewers are required');
  const valid = reviews.map(r => {
    if (!isObject(r) || hashBody(r, 'review_sha256') !== r.review_sha256) throw new Error('REVIEW_INTEGRITY_INVALID');
    if (r.proposal_id !== proposal.proposal_id || r.proposal_manifest_sha256 !== proposal.manifest_sha256 || r.candidate_sha256 !== proposal.candidate.sha256) throw new Error('REVIEW_BINDING_MISMATCH');
    return r;
  });
  const ids = valid.map(r => r.reviewer_id);
  if (new Set(ids).size !== ids.length) throw new Error('DUPLICATE_REVIEWER');
  const disagreements = [];
  for (const claim of proposal.claims) {
    const results = valid.map(r => r.claim_results.find(c => c.claim_id === claim.id));
    if (results.some(x => !x) || new Set(results.map(x => x.verdict)).size > 1) {
      disagreements.push({ claim_id: claim.id, kind: 'CLAIM_REVIEW_DIVERGENCE' });
    }
  }
  for (const r of valid) for (const c of r.counterexamples) {
    if (c.status !== 'refuted') disagreements.push({ counterexample_id: c.id, status: c.status, reviewer_id: r.reviewer_id });
  }
  if (new Set(valid.map(r => r.verdict)).size > 1) disagreements.push({ kind: 'OVERALL_VERDICT_DIVERGENCE' });
  const reproduced = valid.flatMap(r => r.counterexamples).filter(c => c.status === 'reproduced');
  const failedGates = valid.flatMap(r => REQUIRED_GATES.filter(g => r.gates[g] === false).map(g => ({ reviewer_id: r.reviewer_id, gate: g })));
  const accepted = valid.filter(r => r.verdict === VERDICTS.ACCEPT && r.independence_attested &&
    REQUIRED_GATES.every(g => r.gates[g] === true) && r.claim_results.every(c => c.verdict === VERDICTS.ACCEPT));
  const independent = key => new Set(accepted.map(r => r[key])).size >= required;
  let decision = 0, code = 'INSUFFICIENT_INDEPENDENT_EVIDENCE';
  if (reproduced.length || failedGates.length || valid.some(r => r.verdict === VERDICTS.REJECT)) { decision = -1; code = reproduced.length ? 'REPRODUCED_COUNTEREXAMPLE' : failedGates.length ? 'MANDATORY_GATE_FAILED' : 'REVIEWER_REJECTED'; }
  else if (disagreements.length) code = 'UNRESOLVED_DISAGREEMENT';
  else if (accepted.length >= required && independent('reviewer_id') && independent('execution_id') && independent('isolation_id')) { decision = 1; code = 'ALL_GATES_PASSED'; }
  const body = {
    protocol: REVIEW_PROTOCOL, task_id: proposal.task_id, proposal_id: proposal.proposal_id,
    candidate_sha256: proposal.candidate.sha256, decision,
    label: decision === 1 ? 'ACCEPT' : decision === -1 ? 'REJECT' : 'ABSTAIN',
    code, required_reviewers: required,
    review_ids: valid.map(r => r.review_sha256).sort(),
    disagreements, reproduced_counterexamples: reproduced.map(c => c.id).sort(),
    failed_gates: failedGates, accepted_reviewers: accepted.map(r => r.reviewer_id).sort()
  };
  return deepFreeze({ ...body, decision_sha256: digest(body) });
}
