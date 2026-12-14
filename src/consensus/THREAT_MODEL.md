# UF-09 Consensus — Threat model

| Threat | Control | Residual boundary |
|---|---|---|
| Proposer self-approval | Disabled by default; enforced on write and replay | Policy can explicitly enable it |
| Outsider or spoofed voter | Captured electorate plus mandatory host authentication callback | Callback must verify cryptographic identity |
| Duplicate/concurrent votes | Immutable voter slot and serialized engine mutations | Multi-process writers require transactional uniqueness |
| Abstention laundering | Abstentions count only toward participation | Thresholds remain policy choices |
| Early finalization | All eligible votes or expiry required | Expiry relies on trusted host clock |
| Quorum dilution | Electorate snapshot and deterministic tally | Membership authority is external |
| Dissent erasure | Append-only event history and hash chain | Full rewrite needs independently anchored checkpoint to detect |
| Event tampering/reordering | Envelope validation, event hash, sequence, logical clock, replay | Hash chain is not a signature |
| Unauthorized coordinator | Mandatory default-deny authorization callback | Host must enforce role/capability policy |
| Artifact substitution | Receipt binds lowercase SHA-256 digest | Caller must hash exact release bytes |
| Concurrent proposals/votes | Per-engine serialized mutation queue | No cross-process/distributed lock |
| Restart/rollback | Independent replay validates event history | EventBus hydration and trusted checkpoint are host integration requirements |

## Release gates still open

1. Bind voter and coordinator callbacks to authenticated Ed25519 identities and managed key rotation.
2. Anchor signed checkpoints outside the event store.
3. Provide transactional multi-process uniqueness/locking and replicated quorum protocol if distributed consensus is required.
4. Hydrate EventBus stream state from verified history on restart.
5. Run CI and multi-process crash/recovery tests on the target deployment.
