/**
 * Seegool Privacy Guardian — regression tests.
 * Creator: Zachary Dakota Hulse
 * Run with: node --experimental-strip-types --test packages/privacy-core/test/consensus.test.ts
 */

import test from "node:test";
import assert from "node:assert/strict";
import { evaluatePrivacyGate } from "../src/consensus.ts";
import { hasValidConsent } from "../src/contracts.ts";
import type { PrivacyGateInput, PrivacyReview, ConsentGrant } from "../src/contracts.ts";

const affirm = (reviewerId: string): PrivacyReview => ({
  reviewId: `review-${reviewerId}`,
  workerId: "W13",
  reviewerId,
  decision: "AFFIRM",
  evidence: ["test-report"],
  findings: [],
  policyVersion: "1",
});

const validInput = (): PrivacyGateInput => ({
  declaredFlowIds: ["local-read"],
  observedFlowIds: ["local-read"],
  requiredEvidence: ["flow-map", "test-report"],
  suppliedEvidence: ["flow-map", "test-report"],
  reviews: [affirm("W13"), affirm("W01")],
  requiredReviewerIds: ["W13", "W01"],
});

test("unanimous evidence-backed reviews affirm", () => {
  assert.equal(evaluatePrivacyGate(validInput()).decision, "AFFIRM");
});

test("undeclared observed flow is rejected", () => {
  const input = validInput();
  input.observedFlowIds.push("unknown-egress");
  assert.equal(evaluatePrivacyGate(input).decision, "REJECT");
});

test("missing runtime evidence requires evidence", () => {
  const input = validInput();
  input.observedFlowIds = [];
  assert.equal(evaluatePrivacyGate(input).decision, "NEEDS_EVIDENCE");
});

test("missing required reviewer cannot affirm", () => {
  const input = validInput();
  input.reviews = [affirm("W13")];
  assert.equal(evaluatePrivacyGate(input).decision, "NEEDS_EVIDENCE");
});

test("any required reviewer rejection rejects", () => {
  const input = validInput();
  input.reviews[1] = { ...affirm("W01"), decision: "REJECT", findings: ["undeclared endpoint"] };
  assert.equal(evaluatePrivacyGate(input).decision, "REJECT");
});

test("missing evidence cannot affirm", () => {
  const input = validInput();
  input.suppliedEvidence = ["flow-map"];
  assert.equal(evaluatePrivacyGate(input).decision, "NEEDS_EVIDENCE");
});

test("no reviewer quorum cannot affirm", () => {
  const input = validInput();
  input.requiredReviewerIds = [];
  assert.equal(evaluatePrivacyGate(input).decision, "NEEDS_EVIDENCE");
});

const grant: ConsentGrant = {
  subjectId: "user-1",
  scope: "sync:calendar",
  purpose: "user-requested-calendar-sync",
  recipient: "calendar-provider",
  grantedAt: "2026-01-01T00:00:00.000Z",
  expiresAt: null,
  revokedAt: null,
};

test("consent matches exact subject, scope, purpose, and recipient", () => {
  assert.equal(hasValidConsent([grant], "user-1", "sync:calendar", "user-requested-calendar-sync", "calendar-provider", new Date("2026-02-01")), true);
  assert.equal(hasValidConsent([grant], "user-1", "sync:mail", "user-requested-calendar-sync", "calendar-provider", new Date("2026-02-01")), false);
});

test("revoked and expired consent are invalid", () => {
  const revoked = { ...grant, revokedAt: "2026-01-15T00:00:00.000Z" };
  const expired = { ...grant, expiresAt: "2026-01-15T00:00:00.000Z" };
  const now = new Date("2026-02-01");
  assert.equal(hasValidConsent([revoked], "user-1", grant.scope, grant.purpose, grant.recipient, now), false);
  assert.equal(hasValidConsent([expired], "user-1", grant.scope, grant.purpose, grant.recipient, now), false);
});
