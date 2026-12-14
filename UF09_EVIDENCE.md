# UF-09 Consensus — Evidence and handoff

Repository: `HeavenzFire/EntangledMultimodalSystem-3`  
Component: `src/consensus/`  
Shared event contract: `heavenzfire.event.v1`  
Handoff contract: `heavenzfire.packet.v1`  
Date: 2026-12-14

## Role-separated work record

- Builder: implemented the quorum policy engine, event contract registration, append-before-state-advance flow, receipt binding, and replay verifier.
- Tester: executed the focused Node.js acceptance suite locally (Node v22.16.0): `node --test tests/consensus.test.mjs tests/events.test.mjs` — **22 passed, 0 failed (14 UF-09 consensus + 8 event-contract/EventBus)** (13 UF-09 consensus tests + 8 event-contract/EventBus integration tests).
- Adversary: exercised self-approval, outsider identity, unauthenticated voter, duplicate and concurrent vote races, abstention threshold manipulation, early finalization, unauthorized coordinator, rejected commit, event tampering, duplicate IDs, and bus failure.
- Documenter: added API/decision semantics, threat model, residual security boundaries, and integration gates.

These are separated review roles/workstreams, not claims of four independently authenticated agents or an external audit.

## Acceptance evidence

| Check | Result |
|---|---|
| heavenzfire.event.v1 envelope + event type contracts | PASS |
| Captured electorate and proposer exclusion | PASS |
| Default-deny voter authentication | PASS |
| Immutable vote / concurrent duplicate race | PASS |
| Abstention participation vs decisive approval ratio | PASS |
| Quorum + minimum approval count | PASS |
| All-votes-or-expiry finalization | PASS |
| Dissent preservation | PASS |
| Coordinator authorization | PASS |
| Approved-only commit + artifact-bound receipt | PASS |
| Event hash chain and duplicate-ID detection | PASS |
| Independent replay of tally, decision, dissent, and receipt | PASS |
| Event-bus rejection does not mutate consensus projection | PASS |

## Integration and limitations

This implementation consumes the EventBus contract/event bus from the UF event-contract branch and uses its durable-append-before-acceptance behavior. It is a deterministic governance decision protocol, **not a distributed Byzantine consensus implementation**. No claim is made that voter callbacks are already wired to production cryptographic identity, that checkpoints are externally anchored, that EventBus state has restart hydration, or that multi-process replication has been tested. GitHub Actions is the authoritative integration check after this branch is pushed.

## Handoff packet

```json
{
  "schema": "heavenzfire.packet.v1",
  "component": "UF-09-consensus",
  "repository": "HeavenzFire/EntangledMultimodalSystem-3",
  "branch": "feat/uf09-consensus-20261214",
  "event_schema": "heavenzfire.event.v1",
  "status": "implemented-local-tests-passed-ci-pending",
  "evidence": {
    "test_command": "node --test tests/consensus.test.mjs tests/events.test.mjs",
    "passed": 22,
    "consensus_tests": 14,
    "event_contract_tests": 8,
    "failed": 0,
    "node": "v22.16.0"
  },
  "merge_authority": "Zach",
  "merge_authorized": false
}
```
