# 16-Agent Orchestrator — Cycle 1
**Owner attribution:** Zachary Dakota Hulse  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Worker:** 5/8  
**Status:** Design baseline; implementation and runtime validation pending.

## 1. Scope and invariants

Define a bounded orchestrator for sixteen logical agents. The orchestrator coordinates work; it does not grant agents implicit access to tools, secrets, files, networks, or other agents' state.

Invariants:
- Every task has a stable ID, schema version, owner, deadline, budget, idempotency key, and audit correlation ID.
- Every agent has an explicit role, capability allowlist, input/output contract, resource ceiling, and health state.
- Routing is deterministic for the same registry snapshot, task, and policy version.
- State transitions are validated and append-only audit events record material decisions.
- Retries are bounded and permitted only for idempotent work or work protected by an idempotency key.
- Agent failures are isolated; one agent cannot silently corrupt another agent's state.
- Secrets are not placed in prompts, logs, task payloads, or shared state.
- No task is marked complete until its required verifier and quality gates pass.

## 2. Sixteen logical roles

| ID | Role | Primary responsibility |
|---|---|---|
| A01 | Intake | Validate requests and reject malformed envelopes |
| A02 | Planner | Decompose goals into bounded tasks and dependencies |
| A03 | Prioritizer | Apply deterministic priority and deadline policy |
| A04 | Router | Select eligible agents by capability and policy |
| A05 | Scheduler | Enforce concurrency, queue fairness, and budgets |
| A06 | Execution Alpha | Execute assigned specialist tasks |
| A07 | Execution Beta | Execute independent or parallel specialist tasks |
| A08 | Integration | Combine outputs against declared schemas |
| A09 | Evidence Verifier | Check provenance, claims, and required artifacts |
| A10 | Test Verifier | Run or inspect required automated tests |
| A11 | Security Reviewer | Check permissions, boundaries, and threat controls |
| A12 | Recovery Manager | Checkpoint, retry, compensate, or quarantine |
| A13 | Consensus Coordinator | Collect ternary votes and enforce blocking rules |
| A14 | Observability | Emit metrics, traces, and structured events |
| A15 | Capacity Optimizer | Recommend safe queue and resource adjustments |
| A16 | Coordinator | Publish final state and handoff summary |

These are logical roles, not a claim that sixteen independent processes are currently running. Roles may be hosted by fewer processes if isolation and identity remain explicit.

## 3. Task envelope

Required fields:
- task_id: globally unique stable identifier
- schema_version: explicit envelope version
- parent_task_id: nullable lineage reference
- idempotency_key: required for replayable side effects
- requested_role: logical capability requested
- payload_ref: reference to validated input, not an unrestricted filesystem path
- priority: bounded enum, not arbitrary caller-controlled weight
- deadline_at: absolute deadline
- budget: max_attempts, max_runtime_ms, max_tokens, max_external_calls
- policy_version: routing and authorization policy snapshot
- trace_id: end-to-end correlation
- owner: Zachary Dakota Hulse (project attribution; not an execution identity)

Outputs must include task_id, agent_id, agent_version, status, result_ref, evidence_refs, started_at, finished_at, and error_code when applicable.

## 4. Scheduling and routing

1. Validate envelope and authorization before enqueue.
2. Resolve dependencies; do not schedule blocked tasks.
3. Filter agents by declared capability, health, policy, and remaining budget.
4. Choose deterministically using policy version, priority class, queue age, and stable agent ID as tie-breaker.
5. Enforce global and per-agent concurrency ceilings.
6. Apply queue fairness so low-priority work cannot starve indefinitely.
7. Reserve budget before dispatch; release unused reservation on completion or cancellation.
8. Reject dispatch when no eligible agent exists; report a structured reason rather than silently rerouting.

No automatic privilege escalation. Human approval remains required for destructive, financial, credential, or externally publishing actions unless a separately reviewed policy explicitly authorizes them.

## 5. State machine and isolation

Allowed states:
RECEIVED -> VALIDATED -> QUEUED -> LEASED -> RUNNING -> VERIFYING -> SUCCEEDED

Alternative terminal or recovery states:
REJECTED, ABSTAINED, FAILED, TIMED_OUT, CANCELLED, QUARANTINED, ROLLBACK_REQUIRED.

- Lease has an expiry and fencing token; stale workers cannot commit after lease replacement.
- Each agent writes only to its own result namespace.
- Shared state changes use validated events and compare-and-swap/version checks.
- Circuit breaker opens after a configured failure threshold and half-opens only under a controlled probe.
- Retries use bounded exponential backoff with jitter and a total deadline.
- Non-idempotent partial effects require compensation or quarantine, never blind replay.
- Cancellation propagates to descendants and releases leases and reservations.

## 6. Ternary consensus and quality gates

Each named reviewer returns exactly one vote:
- ACCEPT (+1): evidence and assigned checks pass.
- REJECT (-1): a confirmed blocking defect; any valid REJECT blocks release.
- ABSTAIN (0): evidence or test coverage is insufficient; reason is mandatory.

A proposal is accepted only when required reviewers have voted, quorum is met, no REJECT exists, and all mandatory gates pass. Abstentions do not count as approvals. Conflicting evidence triggers re-verification.

Required gates: schema validation, authorization review, evidence provenance, tests actually executed, failure-path checks, resource-budget checks, rollback/compensation plan, and independent verification. A test not run must be reported as NOT RUN, never PASS.

## 7. Observability

Emit structured events for task accepted/rejected, queued, leased, started, retried, timed out, cancelled, verified, completed, quarantined, and rolled back.

Minimum metrics:
- queue depth and oldest-task age
- dispatch latency and end-to-end duration
- success/failure/timeout/retry rates
- per-agent availability and circuit-breaker state
- budget consumption and exhaustion
- verification failures and consensus outcomes

Logs must redact secrets and sensitive payloads. Trace IDs connect planner, scheduler, agent, verifier, and recovery events. Health checks distinguish process liveness from readiness and dependency health.

## 8. Rollback and recovery

Before any stateful or externally visible action, record a checkpoint and recovery strategy. On failure: stop new dispatch to the affected agent, fence its lease, preserve evidence, classify whether retry is safe, compensate or restore when possible, then re-run verification. Never roll back unrelated successful tasks.

## 9. Cycle 1 acceptance checklist

- [ ] Agent role contracts and capability allowlists implemented.
- [ ] Task envelope and state machine implemented with schema tests.
- [ ] Deterministic router and bounded scheduler implemented.
- [ ] Lease fencing, idempotency, retry, cancellation, and circuit breakers tested.
- [ ] Observability and secret redaction tested.
- [ ] Failure injection and recovery tests executed.
- [ ] Independent cross-verification recorded.
- [ ] Rollback procedure demonstrated.

## 10. Current execution record

- Repository metadata checked; default branch is main.
- Dedicated branch created: workers/worker-5-16-agent-orchestrator-2026-12-15.
- This document is a design baseline only.
- No application code has been changed.
- No automated tests have been run in this cycle.
- No runtime agent pool has been launched.
- No background or indefinite execution is available from this chat.

**Initial consensus:** ABSTAIN — design baseline recorded; implementation, independent review, and tests remain outstanding.
