# 16-Agent Orchestrator Quality Gates

**Author:** Zachary Dakota Hulse  
**Work item:** Job 6/8 — orchestration quality gates only.

## Contract

- The orchestrator has exactly 16 stable identities: `agent-01` through `agent-16`.
- Dispatch intent is persisted to SQLite before a caller invokes any external worker. A first dispatch returns the 16 identities; an exact replay returns an empty tuple. A changed payload or altered dispatch set under the same run ID raises `ValueError`.
- The dispatch ledger uses a primary key per `run_id:agent_id`, a unique `(run_id, agent_id)` constraint, an immediate transaction, WAL, and FULL synchronous durability.
- Each agent must return one result with at least one evidence reference. Each result must receive exactly one independent review from a different registered agent, also with evidence.
- Consensus is deterministic: any explicit FAIL yields FAIL; absent/invalid/duplicate evidence, missing agents, missing reviews, or UNKNOWN votes yield UNKNOWN; only a complete, evidence-backed all-PASS set yields PASS.
- Merge and deploy authorization are separate gate decisions. Neither is authorized unless its verdict is PASS.
- Every dispatch and every merge/deploy decision is appended to an SQLite audit table. Update/delete triggers reject mutation of audit rows. Gate audit events include the submitted votes and evidence references.

## Minimal integration

```python
from heavenzfire_orchestrator.quality_gates import (
    AgentResult, CrossReview, DispatchLedger, Evidence,
    SixteenAgentOrchestrator, Verdict,
)

ledger = DispatchLedger(".heavenzfire/orchestrator.sqlite3")
orchestrator = SixteenAgentOrchestrator(ledger)

# Call this before handing work to external agents. Only a non-empty result
# authorizes the caller to issue the initial dispatch.
new_dispatches = orchestrator.dispatch("build-2026-12-14-001", b"immutable-task-payload")
if new_dispatches:
    # The surrounding worker adapter dispatches each returned agent exactly once.
    pass

# Construct these only from actual agent output and independently produced review
# evidence. Do not synthesize PASS votes or evidence.
results = [...]  # 16 AgentResult records
reviews = [...]  # 16 CrossReview records; reviewer_agent != subject_agent

merge_decision = orchestrator.authorize_merge(results, reviews)
if not merge_decision.authorized:
    raise RuntimeError("Merge blocked: " + merge_decision.verdict.value)

deploy_decision = orchestrator.authorize_deploy(results, reviews)
if not deploy_decision.authorized:
    raise RuntimeError("Deployment blocked: " + deploy_decision.verdict.value)

# Immutable audit history is available via:
audit = ledger.audit_events()
```

## Verification

Run:

```bash
python -m unittest discover -s tests -p "test_16_agent_quality_gates.py" -v
python -m py_compile heavenzfire_orchestrator/quality_gates.py
```

GitHub Actions workflow: `.github/workflows/16-agent-quality-gates.yml`.

**Repository enforcement note:** a workflow creates a CI check, but GitHub repository rules/branch protection must separately mark **16-agent orchestration / ternary consensus** as a required status check for `main`. Deployment environments must also require this check (or consume the recorded deploy decision). This code does not silently alter repository settings or claim that branch protection is already enabled.

**Scope boundary:** this package records dispatch authorization and evaluates orchestration evidence; it does not itself start 16 remote agents, merge pull requests, deploy artifacts, or certify that an external reviewer is trustworthy. The caller must dispatch only the returned identities and submit real, independently generated evidence.
