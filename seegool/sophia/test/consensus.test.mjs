/**
 * Sophia W09 consensus tests.
 * Created by Zachary Dakota Hulse.
 * Run: node --test seegool/sophia/test/consensus.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { evaluateConsensus } from "../src/consensus.mjs";

const requiredReviewers = ["W01", "W07", "W09"];
const vote = (reviewerWorkerId, decision = "affirm", extra = {}) => ({
  proposalId: "proposal-1", reviewerWorkerId, decision,
  evidenceRefs: ["sha256:example"], ...extra
});

test("unanimous affirmative votes produce affirm", () => {
  const result = evaluateConsensus({
    proposalId: "proposal-1", requiredReviewers,
    votes: requiredReviewers.map(id => vote(id))
  });
  assert.equal(result.decision, "affirm");
  assert.deepEqual(result.evidenceRefs, ["sha256:example"]);
});

test("one reject vetoes affirmative votes", () => {
  const result = evaluateConsensus({
    proposalId: "proposal-1", requiredReviewers,
    votes: [vote("W01"), vote("W07", "reject"), vote("W09")]
  });
  assert.equal(result.decision, "reject");
});

test("missing reviewer means needs-evidence, never implicit approval", () => {
  const result = evaluateConsensus({
    proposalId: "proposal-1", requiredReviewers,
    votes: [vote("W01"), vote("W07")]
  });
  assert.equal(result.decision, "needs-evidence");
});

test("needs-evidence blocks consensus", () => {
  const result = evaluateConsensus({
    proposalId: "proposal-1", requiredReviewers,
    votes: [vote("W01"), vote("W07", "needs-evidence"), vote("W09")]
  });
  assert.equal(result.decision, "needs-evidence");
});

test("duplicate reviewer vote blocks consensus", () => {
  const result = evaluateConsensus({
    proposalId: "proposal-1", requiredReviewers,
    votes: [vote("W01"), vote("W01"), vote("W07"), vote("W09")]
  });
  assert.equal(result.decision, "needs-evidence");
});

test("unrequested reviewer cannot satisfy a required vote", () => {
  const result = evaluateConsensus({
    proposalId: "proposal-1", requiredReviewers,
    votes: [vote("W01"), vote("W07"), vote("W99")]
  });
  assert.equal(result.decision, "needs-evidence");
});

test("duplicate required reviewer configuration is rejected", () => {
  assert.throws(() => evaluateConsensus({
    proposalId: "proposal-1",
    requiredReviewers: ["W01", "W01"],
    votes: []
  }), /duplicates/);
});
