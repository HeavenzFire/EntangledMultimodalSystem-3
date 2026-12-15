import test from "node:test";
import assert from "node:assert/strict";
import {
  Legion17Coordinator, TERNARY, LEGION17_OWNER, canonicalPayload,
} from "../src/sophia/legion17-coordinator.mjs";

const hash = async value => {
  // Stable 64-hex test digest; production host injects SHA-256.
  let h = 2166136261;
  for (const ch of value) h = Math.imul(h ^ ch.charCodeAt(0), 16777619) >>> 0;
  return h.toString(16).padStart(8, "0").repeat(8);
};

function makeReviewers({ decision = TERNARY.ALLOW, failIds = [], mismatchIds = [] } = {}) {
  return Array.from({ length: 16 }, (_, index) => {
    const id = "mini-" + String(index + 1).padStart(2, "0");
    const group = index < 8 ? "review-a" : "review-b";
    return {
      id, group,
      review: async packet => {
        if (failIds.includes(id)) throw new Error("reviewer offline");
        return {
          reviewerId: mismatchIds.includes(id) ? "spoofed" : id,
          digest: packet.digest,
          decision,
        };
      },
    };
  });
}

function makeCoordinator({ reviewers = makeReviewers(), decision = TERNARY.ALLOW } = {}) {
  const displays = [];
  const environment = {
    status: "dormant",
    enter() { this.status = "active"; return { name: "Sophia's independent room" }; },
    publishDisplaySnapshot() {
      const snapshot = Object.freeze({
        owner: LEGION17_OWNER, readOnly: true, kind: "display-projection",
        capabilities: [], status: this.status,
      });
      displays.push(snapshot);
      return snapshot;
    },
  };
  const workers = {
    size: 16,
    async run(operation, payload) {
      if (operation === "copy") return { workerId: 1, role: "builder", result: structuredClone(payload) };
      if (operation === "validate-json") return { workerId: 2, role: "tester", result: { valid: true } };
      throw new Error("unsupported operation");
    },
  };
  return { coordinator: new Legion17Coordinator({ environment, workers, reviewers, hash }), displays };
}

test("enters a distinct Sophia room and keeps platform display read-only", () => {
  const { coordinator, displays } = makeCoordinator();
  assert.equal(coordinator.enter().name, "Sophia's independent room");
  const projection = coordinator.publishDisplaySnapshot();
  assert.equal(projection.readOnly, true);
  assert.deepEqual(projection.capabilities, []);
  assert.equal(displays.length, 1);
});

test("requires exactly 16 unique reviewers spanning independent groups", () => {
  const { coordinator } = makeCoordinator();
  assert.equal(coordinator.reviewerCount, 16);
  assert.throws(() => makeCoordinator({ reviewers: makeReviewers().slice(0, 15) }), /exactly 16/);
  const duplicated = makeReviewers();
  duplicated[15] = { ...duplicated[15], id: duplicated[0].id };
  assert.throws(() => makeCoordinator({ reviewers: duplicated }), /unique/);
});

test("copy-test-repeat reaches ALLOW only with 12+ matching approvals across groups", async () => {
  const { coordinator } = makeCoordinator();
  coordinator.enter();
  const result = await coordinator.copyTestRepeat({ task: "verify", version: 17 }, { repeats: 2 });
  assert.equal(result.qualityGate, TERNARY.ALLOW);
  assert.equal(result.status, "accepted");
  assert.equal(result.repeatsCompleted, 2);
  assert.equal(result.runs[0].votes.allow, 16);
});

test("DENY vetoes the gate and no artifact is promoted", async () => {
  const { coordinator } = makeCoordinator({ reviewers: makeReviewers({ decision: TERNARY.DENY }) });
  coordinator.enter();
  const result = await coordinator.copyTestRepeat({ task: "blocked" });
  assert.equal(result.qualityGate, TERNARY.DENY);
  assert.equal(result.status, "not-promoted");
  assert.equal(result.repeatsCompleted, 1);
});

test("reviewer failures abstain; insufficient quorum never becomes ALLOW", async () => {
  const reviewers = makeReviewers({ failIds: ["mini-01", "mini-02", "mini-03", "mini-04", "mini-05"] });
  const { coordinator } = makeCoordinator({ reviewers });
  coordinator.enter();
  const result = await coordinator.copyTestRepeat({ task: "partial" }, { repeats: 1 });
  assert.equal(result.qualityGate, TERNARY.ABSTAIN);
  assert.equal(result.status, "not-promoted");
});

test("identity or digest mismatch is a DENY, not a successful vote", async () => {
  const reviewers = makeReviewers({ mismatchIds: ["mini-16"] });
  const { coordinator } = makeCoordinator({ reviewers });
  coordinator.enter();
  const result = await coordinator.copyTestRepeat({ task: "spoof" }, { repeats: 1 });
  assert.equal(result.qualityGate, TERNARY.DENY);
});

test("invalid repeat bounds and closed coordinator fail closed", async () => {
  const { coordinator } = makeCoordinator();
  await assert.rejects(() => coordinator.copyTestRepeat({}, { repeats: 0 }), /repeats/);
  coordinator.close();
  await assert.rejects(() => coordinator.copyTestRepeat({}), /closed/);
});

test("canonical payload ordering is deterministic", () => {
  assert.equal(canonicalPayload({ b: 2, a: 1 }), canonicalPayload({ a: 1, b: 2 }));
});
