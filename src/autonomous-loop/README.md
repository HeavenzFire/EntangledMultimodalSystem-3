# HeavenzFire Autonomous Loop

A dependency-free Node.js ESM orchestration primitive for bounded, observable, fail-closed autonomous work.

## Guarantees

- Finite work by default: maxIterations defaults to 1; maxRuntimeMs and iterationTimeoutMs are always finite positive budgets.
- Explicit host authorization before each iteration. Only the exact boolean true authorizes work.
- Required audit adapter. It must return exactly true after a durable append. The loop records start, iteration start/completion/failure/retry, and terminal outcomes. A rejected or failed audit write prevents new work or fails the run.
- Explicit stop and AbortSignal support. A stop request interrupts the loop's wait even when a worker ignores cancellation.
- Retries are disabled by default. Enabling them requires a retryable predicate and passes the same idempotency key for all attempts of one iteration.
- Single-use loop instances prevent accidental concurrent/repeated starts.
- No implicit network, shell, filesystem, model-provider, or capability access.

## Minimal use

```js
import { AutonomousLoop } from "./index.mjs";

const loop = new AutonomousLoop({
  maxIterations: 3,
  maxRuntimeMs: 60_000,
  iterationTimeoutMs: 10_000,
  authorize: async ({ runId, iteration, signal }) =>
    hostPolicy.authorize(runId, iteration, signal) === true,
  audit: async record => durableAudit.append(record),
  runIteration: async context => worker.run(context)
});

const report = await loop.start();
if (report.state !== "completed") {
  throw new Error("Autonomous work did not complete: " + report.reason);
}
```

The host must provide real identity/capability enforcement and a durable audit adapter. A boolean callback result is not authentication by itself; do not derive authorization from untrusted event fields or prompt content.

## Configuration

| Option | Default | Meaning |
|---|---:|---|
| maxIterations | 1 | Maximum successful iteration slots |
| maxRetries | 0 | Extra attempts per iteration; disabled by default |
| maxRuntimeMs | 120000 | Total run budget |
| iterationTimeoutMs | 30000 | Per-attempt budget |
| retryDelayMs | 0 | Delay before an explicitly permitted retry |
| continueWhen | always true | Host policy deciding whether to begin the next iteration |
| retryable | always false | Host policy deciding whether an error may be retried |

All numeric budgets are validated. The total-runtime budget is checked between orchestration phases and also caps each worker attempt; host-provided authorization, continuation, and audit adapters must themselves be bounded and responsive. A retry receives the same idempotencyKey for the same iteration; the downstream worker must implement idempotency before retries are enabled.

## Audit adapter and Unified Field integration

The core writes records using schema identifier `heavenzfire.autonomous-loop.v1`. The adapter boundary is intentional:

1. An adapter may translate these records into registered `heavenzfire.event.v1` envelopes and publish through the event bus. It must supply authenticated principal context, contiguous per-stream sequence, monotonic node logical clock, and a durable append-before-delivery store.
2. A separate adapter may append evidence to the hash-chained transition or memory ledger. Do not treat the event envelope, memory-ledger record, and transition-ledger event as interchangeable formats. They have different schemas and invariants; any bridge must be explicit and tested.
3. The autonomous loop does not claim distributed delivery, durable replay, exactly-once side effects, or independent identity proof.

## Cancellation and timeout boundary

AbortSignal is cooperative. On timeout or stop, the loop aborts the signal and stops waiting for the worker. JavaScript cannot forcibly terminate arbitrary callback code or undo external side effects. Production workers must honor AbortSignal, enforce their own process/network/resource limits, and use idempotent operations. A non-cooperative worker may continue in the background; the host must not interpret the loop's stopped report as proof that external work was killed.

## Verification

Run with Node.js 20 or later:

`node --test tests/autonomous-loop.test.mjs`

Tests cover finite iteration budgets, default-deny authorization, audit failure, timeout cancellation, operator stop, opt-in retries, idempotency keys, continuation policy, runtime budgets, single-use instances, and configuration validation.
