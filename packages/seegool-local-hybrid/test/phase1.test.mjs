/**
 * W14 — Seegool Local/Hybrid Sovereign
 * Creator: Zachary Dakota Hulse
 */
import test from "node:test";
import assert from "node:assert/strict";
import { evaluateConsensus, VERDICTS } from "../src/consensus.mjs";
import {
  createOperationEnvelope, createOutbox, LOCALITY, selectExecutionTarget,
} from "../src/contracts.mjs";

test("consensus affirms only with every required evidence-backed approval", () => {
  const result = evaluateConsensus({
    requiredReviewers: ["W01", "W08", "W13"],
    votes: [
      { reviewer: "W01", verdict: "affirm", evidenceRef: "sha256:a" },
      { reviewer: "W08", verdict: "affirm", evidenceRef: "sha256:b" },
      { reviewer: "W13", verdict: "affirm", evidenceRef: "sha256:c" },
    ],
  });
  assert.equal(result.verdict, VERDICTS.AFFIRM);
});

test("missing review or evidence abstains", () => {
  assert.equal(evaluateConsensus({
    requiredReviewers: ["W01", "W08"],
    votes: [{ reviewer: "W01", verdict: "affirm", evidenceRef: "proof" }],
  }).verdict, VERDICTS.NEEDS_EVIDENCE);

  assert.equal(evaluateConsensus({
    requiredReviewers: ["W01"],
    votes: [{ reviewer: "W01", verdict: "affirm", evidenceRef: " " }],
  }).verdict, VERDICTS.NEEDS_EVIDENCE);
});

test("any required rejection blocks consensus", () => {
  assert.equal(evaluateConsensus({
    requiredReviewers: ["W01", "W08"],
    votes: [
      { reviewer: "W01", verdict: "affirm", evidenceRef: "proof" },
      { reviewer: "W08", verdict: "reject", evidenceRef: "counter-proof" },
    ],
  }).verdict, VERDICTS.REJECT);
});

test("local compute is selected first and remote escalation requires explicit approval", () => {
  assert.equal(selectExecutionTarget({
    localAvailable: true, remoteAvailable: true,
    locality: LOCALITY.USER_APPROVED_REMOTE, remoteApproved: true,
  }), "local");
  assert.equal(selectExecutionTarget({
    localAvailable: false, remoteAvailable: true,
    locality: LOCALITY.LOCAL_PREFERRED, remoteApproved: true,
  }), "unavailable");
  assert.equal(selectExecutionTarget({
    localAvailable: false, remoteAvailable: true,
    locality: LOCALITY.USER_APPROVED_REMOTE, remoteApproved: true,
  }), "remote");
});

test("operation envelope rejects missing identity and unknown classification", () => {
  assert.throws(() => createOperationEnvelope({}), /Missing required/);
  assert.throws(() => createOperationEnvelope({
    operationId: "1", caller: "W01", capability: "search",
    idempotencyKey: "k", dataClassification: "mystery",
  }), /Unknown data classification/);
});

test("outbox deduplicates idempotency keys and acknowledges safely", () => {
  const outbox = createOutbox();
  const envelope = createOperationEnvelope({
    operationId: "op-1", caller: "W01", capability: "search.query",
    idempotencyKey: "same-key",
  });
  const first = outbox.enqueue(envelope);
  const second = outbox.enqueue(envelope);
  assert.equal(first, second);
  assert.equal(outbox.list().length, 1);
  assert.equal(outbox.acknowledge("same-key"), true);
  assert.equal(outbox.list()[0].state, "acknowledged");
  assert.equal(outbox.acknowledge("missing"), false);
});
