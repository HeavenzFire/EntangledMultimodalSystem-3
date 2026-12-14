# Agent 58 — Threat Model

| Threat | Current control | Residual limitation |
|---|---|---|
| Duplicate voting | Unique voter per proposal; immutable vote events | Identity spoofing requires external authentication |
| Outsider voting | Captured electorate check | Membership administration is external |
| Proposer self-approval | Disabled by default | Policy can explicitly enable it |
| Quorum manipulation | Electorate snapshot in proposal event | No membership credential authority |
| Abstention laundering | Abstain counts for participation, not approval | Threshold selection remains a policy decision |
| Early closure | All votes or expiry required | Expiry depends on trusted clock |
| Dissent erasure | Append-only event history | Privileged rewrite can replace an unanchored file |
| Ledger edits | SHA-256 event hash chain | Not signed or externally anchored |
| Unauthorized commit | Approved state and decision event required | Coordinator is a string, not cryptographic auth |
| Artifact substitution | Receipt binds artifact digest | Caller must hash exact artifact bytes |
| Concurrent writers | In-process thread lock and fsync | No multi-process/distributed lock |

## Production acceptance gates

1. Authenticate voters with signed identities and bind votes to verified keys.
2. Publish signed ledger checkpoints to independent storage.
3. Use transactional storage with a unique (proposal_id, voter) constraint.
4. Enforce role-based coordinator authorization.
5. Add multi-process concurrency, crash-recovery, key-rotation, and restore tests.
6. Define policy profiles for routine, security-sensitive, and constitutional changes.
