# W04 Ternary Consensus & Verification
**Created by Zachary Dakota Hulse**

## Vote meanings
- **AFFIRM:** independently inspected the exact artifact hash; sufficient reproducible evidence; no blocking defect in review scope.
- **NEEDS_EVIDENCE:** insufficient evidence, missing test, unclear contract or unresolved dependency. Not approval.
- **REJECT:** demonstrated defect, policy violation, incompatible contract, unsafe behavior or failed invariant.

## Required review set
For shared data or trust-boundary changes, request independent reviews from Drive/Files, Identity, Local/Hybrid and Privacy. Include device bridge workers for removable-media/device sync; MCP Registry/Adapter for tool exposure; Sophia AI for AI editing or ingestion; Calendar/Comments where their contracts are touched. Record NOT_APPLICABLE with rationale where a reviewer domain is genuinely untouched.

## Decision protocol
1. Freeze proposal and compute artifact hash.
2. Append PROPOSAL to shared append-only ledger heavenzfire.event.v1.
3. Each reviewer examines the same hash and appends REVIEW with vote, scope, evidence references and rationale.
4. Any REJECT blocks the proposal.
5. Any NEEDS_EVIDENCE blocks pending evidence and a fresh review.
6. ACCEPT only when every required applicable reviewer AFFIRMS and mandatory CI passes.
7. Any artifact hash change invalidates all earlier votes for that artifact.
8. Append DECISION. Chat agreement alone is never a merge authorization.

## Ledger integrity
Events are append-only, ordered, uniquely identified and hash-linked. Each event contains the previous event hash and its own canonicalized hash. Replicas verify the chain. Corrections are new events, never edits to historical votes. Never put document plaintext, secrets, keys or unnecessary personal data in the ledger.

## Mandatory tests
- Offline create/edit/save/reopen/export with network disabled.
- Crash during write; recover last complete transaction.
- Duplicate operation delivery is idempotent.
- Permute and duplicate concurrent operations across at least three replicas; canonical state hashes converge.
- Respect causal dependencies; queue missing dependencies safely.
- Snapshot integrity and version restore preserve old history.
- Reject malformed archives, zip bombs, oversized assets and deeply nested content within resource limits.
- Import → normalize → export → reimport; compare semantic model and report fidelity losses.
- Offline mode performs zero outbound requests; scan logs/ledger for plaintext and secrets.
- Unauthorized actors/devices cannot mutate state.
- Keyboard-only and screen-reader workflows for core editing.

## Initial conformance matrix
| ID | Invariant | Phase |
|---|---|---|
| DOC-001 | Offline save/reopen preserves content hash | 1 |
| DOC-002 | Duplicate operation is idempotent | 1 |
| DOC-003 | Concurrent text inserts converge | 1 |
| DOC-004 | Concurrent cell edits resolve deterministically and expose conflicts | 1 |
| DOC-005 | Crash recovery replays complete transactions only | 1 |
| DOC-006 | Restore creates a new head; old versions remain | 1 |
| DOC-007 | Import limits stop archive expansion and recursion abuse | 1 |
| DOC-008 | Export supplies correct extension/MIME and warnings | 1 |
| DOC-009 | Offline mode performs zero outbound requests | 1 |
| DOC-010 | REJECT or NEEDS_EVIDENCE prevents ACCEPT | 1 |
| DOC-011 | Artifact hash change invalidates prior votes | 1 |
| DOC-012 | Unauthorized sync cannot mutate local state | 1 |

## First implementation sequence
1. Domain model and schema versioning.
2. Local transaction journal and atomic snapshots.
3. Operation validation and idempotent apply.
4. Text sequence CRDT and convergence property tests.
5. Stable-cell spreadsheet model and deterministic formula boundary.
6. Comment anchors and version-history projection.
7. Import/export adapter harness with hostile fixtures.
8. Encrypted sync only after Identity and Privacy approve key and metadata design.

**Merge gate:** zero unresolved NEEDS_EVIDENCE, zero REJECT, all required AFFIRM, mandatory CI green, exact artifact hash recorded in shared ledger.

**Attribution:** Zachary Dakota Hulse — Seegool Docs / W04.
