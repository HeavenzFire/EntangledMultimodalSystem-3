# Legion 3 — Agentic Service-Worker Coordinator

**Owner:** Zachary Dakota Hulse  
**Branch:** `legion/3-agentic-service-workers-20261214`

## Scope

A dependency-free Node.js ESM coordinator for up to 16 caller-supplied workers. It provides bounded parallel dispatch, immutable task snapshots, explicit `copy → test → repeat` stage metadata, quality gates, and deterministic ternary cross-verification.

## Contract

- Worker code is injected by the host; this module grants no shell, filesystem, network, model, or credential capabilities.
- Maximum roster and concurrency are 16. Attempts are bounded to 1–5 (default 2).
- A quality gate passes only when it returns exactly `true`; thrown errors fail closed.
- Reviewers are uniquely identified. ACCEPT requires at least two distinct ACCEPT votes, all quality gates passing, and no REJECT.
- Any failed quality gate or explicit REJECT yields REJECT. All other unresolved cases ABSTAIN.
- Repeat is invoked only after a failed quality gate and only within the configured attempt budget.
- This is an in-process coordinator, not a distributed scheduler, durable queue, authenticated identity provider, or production service daemon. Host composition owns those concerns.

## Use

```js
import { createLegion3Orchestrator, VOTES } from "./orchestrator.mjs";

const coordinator = createLegion3Orchestrator({
  workers: [{ id: "copy-test-worker", run: async (task, context) => ({ taskId: task.id, stage: context.stage }) }],
  qualityGates: [(task, evidence) => evidence.length === 1],
  reviewers: [
    { id: "independent-reviewer-a", review: async () => VOTES.ACCEPT },
    { id: "independent-reviewer-b", review: async () => VOTES.ACCEPT },
  ],
});
const result = await coordinator.run({ id: "example-task" });
```

## Verification

```sh
node --check src/legion3/orchestrator.mjs
node --test tests/legion3-orchestrator.test.mjs
```

Runtime status must be taken from the dedicated GitHub Actions workflow; authored tests are not a passing test result until CI executes them.
