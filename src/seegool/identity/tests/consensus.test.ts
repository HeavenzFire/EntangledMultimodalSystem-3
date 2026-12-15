/**
 * Seegool W08 — ternary consensus tests.
 * Created by Zachary Dakota Hulse.
 * Run with a TypeScript test runner configured by the repository.
 */

import { describe, expect, it } from "vitest";
import { evaluateConsensus } from "../consensus/ternary";
import { verifyMergeEligibility } from "../consensus/verification";
import type { VerificationVote } from "../contracts/identity";

const policy = { requiredAffirmations: 3, minimumIndependentWorkers: 3 };

function vote(workerId: string, decision: VerificationVote["decision"]): VerificationVote {
  return {
    workerId,
    decision,
    evidenceRefs: ["test:unit-001"],
    reason: "independent review",
    policyVersion: "w08-consensus-v1",
  };
}

describe("W08 ternary consensus", () => {
  it("affirms only when the independent quorum is met", () => {
    expect(evaluateConsensus([
      vote("W01", "affirm"), vote("W06", "affirm"), vote("W07", "affirm"),
    ], policy).decision).toBe("affirm");
  });

  it("rejects when any independent worker rejects", () => {
    expect(evaluateConsensus([
      vote("W01", "affirm"), vote("W06", "reject"), vote("W07", "affirm"),
    ], policy).decision).toBe("reject");
  });

  it("requires evidence when quorum is incomplete", () => {
    expect(evaluateConsensus([
      vote("W01", "affirm"), vote("W06", "affirm"),
    ], policy).decision).toBe("needs-evidence");
  });

  it("does not count duplicate worker votes", () => {
    expect(evaluateConsensus([
      vote("W01", "affirm"), vote("W01", "affirm"), vote("W07", "affirm"),
    ], policy).decision).toBe("needs-evidence");
  });

  it("blocks merge eligibility without test and security evidence", () => {
    const result = verifyMergeEligibility({
      changeId: "W08-phase1",
      branch: "seegool/w08-identity-zachary-dakota-hulse",
      baseBranch: "main",
      testRunRefs: [],
      votes: [vote("W01", "affirm"), vote("W06", "affirm"), vote("W07", "affirm")],
    }, policy);
    expect(result.eligible).toBe(false);
    expect(result.decision).toBe("needs-evidence");
  });
});
