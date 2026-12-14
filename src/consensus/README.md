# UF-09 — Consensus

Dependency-free Node.js ESM consensus-policy layer integrated with the shared `heavenzfire.event.v1` contract and EventBus. Call `registerConsensusContracts(registry)` before constructing the bus, then inject the bus and real identity/capability checks into `ConsensusEngine`.

## Decision rules

- Capture and sort the electorate at proposal creation; reject duplicate/empty members and require proposer membership.
- Proposer voting is disabled by default. Each eligible member casts exactly one immutable approve/reject/abstain vote.
- `authenticateVoter` and `authorizeCoordinator` are mandatory, default-deny host callbacks. Actor labels alone are not authentication.
- Abstentions count toward participation, not the decisive-vote approval ratio.
- Approval requires minimum participation, approval ratio, and minimum approvals. Finalization waits for all eligible votes or expiry; expiry does not waive quorum.
- Preserve dissent and rationale in immutable event history.
- Commit only approved decisions. Receipt binds decision event, decision digest, coordinator, and exact artifact SHA-256.
- Each event carries the shared event envelope and a consensus-local SHA-256 chain (`previous_hash`, `event_hash`). EventBus durably appends before acceptance.
- Mutations serialize within the engine to prevent concurrent duplicate votes and proposal races.
- `replayConsensusEvents()` validates envelope, stream, sequence, clock, chain, immutable votes, quorum tally, decision digest, and receipt bindings while reconstructing state.

## Security boundary

This is deterministic governance consensus, **not** a Byzantine-fault-tolerant distributed consensus algorithm. EventBus/store durability and serialization are provided by the host. Production still requires cryptographic voter authentication, coordinator authorization, trusted key management, independent checkpoint anchoring, and multi-process/distributed replication. On restart, the host must hydrate the EventBus stream state from verified history before accepting new events. Event hashes do not prove evidence was honestly produced.
 
## Test

`node --test tests/consensus.test.mjs tests/events.test.mjs`
