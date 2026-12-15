/**
 * Seegool W08 — ternary consensus tests.
 * Created by Zachary Dakota Hulse.
 * Run: node -r ts-node/register src/seegool/identity/tests/consensus.test.ts
 */

import { test } from "node:test";
import { strict as assert } from "node:assert";
import { evaluateConsensus } from "../consensus/ternary";
import { verifyMergeEligibility } from "../consensus/verification";
import type { VerificationVote } from "../contracts/identity";

const policy = { requiredAffirmations: 3, minimumIndependentWorkers: 3 };

function vote(workerId: string, decision: VerificationVote["decision"]): VerificationVote {
  return {
    workerId, decision, evidenceRefs: ["test:unit-001"],
    reason: "independent review", policyVersion: "w08-consensus-v1",
  };
}

test("W08 consensus affirms only when independent quorum is met", () => {
  assert.equal(evaluateConsensus([
    vote("W01", "affirm"), vote("W06", "affirm"), vote("W07", "affirm"),
  ], policy).decision, "affirm");
});

test("W08 consensus rejects when any worker rejects", () => {
  assert.equal(evaluateConsensus([
    vote("W01", "affirm"), vote("W06", "reject"), vote("W07", "affirm"),
  ], policy).decision, "reject");
});

test("W08 consensus requires evidence when quorum is incomplete", () => {
  assert.equal(evaluateConsensus([
    vote("W01", "affirm"), vote("W06", "affirm"),
  ], policy).decision, "needs-evidence");
});

test("W08 consensus does not count duplicate worker votes", () => {
  assert.equal(evaluateConsensus([
    vote("W01", "affirm"), vote("W01", "affirm"), vote("W07", "affirm"),
  ], policy).decision, "needs-evidence");
});

test("W08 merge gate blocks missing test and security evidence", () => {
  const result = verifyMergeEligibility({
    changeId: "W08-phase1",
    branch: "seegool/w08-identity-zachary-dakota-hulse",
    baseBranch: "main",
    testRunRefs: [],
    votes: [vote("W01", "affirm"), vote("W06", "affirm"), vote("W07", "affirm")],
  }, policy);
  assert.equal(result.eligible, false);
  assert.equal(result.decision, "needs-evidence");
});
