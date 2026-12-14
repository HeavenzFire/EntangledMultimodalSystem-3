# Legion Instance 15 — Consensus Protocol Hardening

Repository: `HeavenzFire/EntangledMultimodalSystem-3`
Branch: `agent15/consensus-hardening-20261214`
Base: `feat/uf09-consensus-20261214`
Component: `src/consensus/independent-review.mjs`
Shared event envelope: `heavenzfire.event.v1`
Handoff: `heavenzfire.packet.v1`
Date: 2026-12-14

## Scope

Adds an evidence-bound independent-review decision layer alongside the existing UF-09 quorum/voting engine. It does not replace the event-sourced vote engine. It requires two or more distinct reviewers, execution IDs, and isolation IDs, all bound to the exact candidate SHA-256 and proposal manifest. Each claim must have evidence references and each reviewer must explicitly pass every mandatory gate. Divergence and unresolved counterexamples abstain; reproduced counterexamples or failed mandatory gates reject.

## Cross-verification

Sibling Agent 13's `HeavenzFire/HeavenzFire/src/consensus/index.cjs` on `agent13/consensus-protocol-20261213` was inspected (source blob `7b64e19917f02a2af8feabe9cfd911c216a0280a`). Its protocol uses ACCEPT/ABSTAIN/REJECT, immutable candidate hashes, claim-level evidence, distinct reviewer/execution/isolation identities, disagreement tracking, and a hash-chained audit-store abstraction. This implementation independently reuses those protocol concepts but has no shared runtime dependency and is implemented as an ES module in the target repository.

## Role-separated review record

- Builder: authored the independent-review gate and tests.
- Tester: authored 8 focused Node.js tests covering canonicalization, candidate binding, quorum independence, proposer exclusion, missing gates, divergence, counterexamples, tampering, and explicit rejection veto. Execution is pending GitHub Actions; no local execution is claimed.
- Adversary: inspected malformed canonical inputs, reviewer duplication, proposer self-review, candidate substitution, tampered review records, missing gate attestations, and unresolved/reproduced counterexamples.
- Documenter: recorded contract, integration boundary, and residual limitations.

These are role-separated work products within one assistant execution, not four independently authenticated agents or an external security audit.

## Verification status

- Source, tests, evidence, and the CI workflow update are committed on a branch only.
- CI workflow `.github/workflows/uf09-consensus.yml` now runs the new independent-review tests alongside the UF-09 and EventBus suites.
- Runtime test status: pending CI; not represented as passed until a workflow run reports success.
- Existing UF-09 event-sourced engine remains the event integration and durable append path.
- This layer is a deterministic multi-reviewer governance gate, not distributed Byzantine consensus and not cryptographic reviewer identity. Identity, execution, and isolation IDs are claims that must be bound by trusted host authorization before production use.
- No merge is authorized. Zach retains merge authority.

## heavenzfire.packet.v1

```json
{
  "schema": "heavenzfire.packet.v1",
  "component": "UF-consensus-independent-review",
  "instance": 15,
  "repository": "HeavenzFire/EntangledMultimodalSystem-3",
  "branch": "agent15/consensus-hardening-20261214",
  "base_branch": "feat/uf09-consensus-20261214",
  "event_schema": "heavenzfire.event.v1",
  "status": "implemented-ci-pending",
  "files": [
    "src/consensus/independent-review.mjs",
    "tests/consensus-independent-review.test.mjs",
    ".github/workflows/uf09-consensus.yml",
    "LEGION15_CONSENSUS_EVIDENCE.md"
  ],
  "test_command": "node --test tests/consensus-independent-review.test.mjs tests/consensus.test.mjs tests/events.test.mjs",
  "merge_authority": "Zach",
  "merge_authorized": false
}
```
