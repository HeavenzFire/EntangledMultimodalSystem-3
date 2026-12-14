import test from 'node:test';
import assert from 'node:assert/strict';
import { canonicalStringify, digest, createReviewProposal, createIndependentReview, evaluateIndependentConsensus } from '../src/consensus/independent-review.mjs';

const candidate = digest('candidate-v1');
const without = (value, key) => { const copy = { ...value }; delete copy[key]; return copy; };
function proposal() {
  return createReviewProposal({ task_id: 'UF-CONSENSUS-15', proposer_id: 'builder', candidate: { revision: 'abc123', sha256: candidate }, claims: [
    { id: 'safety', statement: 'Safety gates are enforced', evidence_refs: ['sha256:evidence-a'] },
    { id: 'replay', statement: 'Replay is deterministic', evidence_refs: ['sha256:evidence-b'] }
  ] });
}
function review(p, reviewer, overrides={}) {
  return createIndependentReview(p, {
    reviewer_id: reviewer, execution_id: 'exec-' + reviewer, isolation_id: 'isolation-' + reviewer,
    candidate_sha256: p.candidate.sha256, verdict: 'ACCEPT', independence_attested: true,
    claim_results: p.claims.map(c => ({ claim_id: c.id, verdict: 'ACCEPT', rationale: 'Reproduced against immutable candidate', evidence_refs: c.evidence_refs })),
    gates: { tests_pass:true, security_review_pass:true, evidence_complete:true, reproducible:true, fresh:true },
    rationale: 'Independent verification completed', evidence_refs: ['sha256:review-' + reviewer], ...overrides
  });
}

test('canonicalization is key-order stable and rejects unsafe values', () => {
  assert.equal(canonicalStringify({b:2,a:1}), canonicalStringify({a:1,b:2}));
  assert.equal(canonicalStringify(-0), '0');
  assert.throws(() => canonicalStringify(Number.NaN), /finite/);
  const cyclic = {}; cyclic.self = cyclic;
  assert.throws(() => canonicalStringify(cyclic), /Circular/);
  assert.throws(() => canonicalStringify(new Date()), /plain objects/);
});

test('proposal binds immutable candidate and evidence-backed claims', () => {
  const p = proposal();
  assert.equal(p.manifest_sha256, digest(without(p, 'manifest_sha256')));
  assert.throws(() => createReviewProposal({ task_id:'x', proposer_id:'b', candidate:{revision:'x',sha256:'bad'}, claims:[] }));
});

test('two distinct independent reviewers accept only the exact same candidate', () => {
  const p = proposal(), a = review(p, 'reviewer-a'), b = review(p, 'reviewer-b');
  const result = evaluateIndependentConsensus(p, [a,b]);
  assert.equal(result.label, 'ACCEPT');
  assert.equal(result.code, 'ALL_GATES_PASSED');
  assert.equal(result.decision_sha256, digest(without(result, 'decision_sha256')));
});

test('proposer cannot review own proposal and duplicate reviewers cannot form quorum', () => {
  const p = proposal();
  assert.throws(() => review(p, 'builder'), /PROPOSER_CANNOT_REVIEW/);
  const a = review(p, 'reviewer-a');
  assert.throws(() => evaluateIndependentConsensus(p, [a,a]), /DUPLICATE_REVIEWER/);
});

test('missing gate, dissent, unresolved counterexample and divergent claims abstain', () => {
  const p = proposal();
  const a = review(p, 'reviewer-a');
  const b = review(p, 'reviewer-b', { gates: { tests_pass:true, security_review_pass:true, evidence_complete:true, reproducible:true, fresh:null } });
  assert.equal(evaluateIndependentConsensus(p,[a,b]).label, 'ABSTAIN');
  const c = review(p, 'reviewer-c', { counterexamples:[{id:'race-1',status:'unresolved',evidence_ref:'sha256:race'}] });
  assert.equal(evaluateIndependentConsensus(p,[a,c]).label, 'ABSTAIN');
});

test('reproduced counterexample or failed mandatory gate rejects', () => {
  const p = proposal();
  const a = review(p, 'reviewer-a', { counterexamples:[{id:'bug-1',status:'reproduced',evidence_ref:'sha256:bug'}] });
  const b = review(p, 'reviewer-b');
  assert.equal(evaluateIndependentConsensus(p,[a,b]).label, 'REJECT');
});

test('tampered review and candidate substitution are rejected', () => {
  const p = proposal(), a = review(p, 'reviewer-a'), b = review(p, 'reviewer-b');
  assert.throws(() => evaluateIndependentConsensus(p,[{...a,rationale:'tampered'},b]), /REVIEW_INTEGRITY_INVALID/);
  assert.throws(() => evaluateIndependentConsensus({...p,candidate:{...p.candidate,sha256:digest('other')}},[a,b]), /PROPOSAL_INTEGRITY_INVALID/);
});

test('an explicit independent REJECT is never overruled by ACCEPT votes', () => {
  const p = proposal();
  const reject = review(p, 'reviewer-a', { verdict: 'REJECT' });
  const accept = review(p, 'reviewer-b');
  const result = evaluateIndependentConsensus(p, [reject, accept]);
  assert.equal(result.label, 'REJECT');
  assert.equal(result.code, 'REVIEWER_REJECTED');
});
