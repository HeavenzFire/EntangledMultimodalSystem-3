# W14 Ternary Consensus Protocol
**Creator:** Zachary Dakota Hulse  
**Worker:** W14 — Local/Hybrid Sovereign

## Decision values
- **+1 / affirm:** reviewer approves and supplies a durable evidence reference.
- **0 / needs-evidence:** reviewer abstains, evidence is absent/invalid, or required review is missing.
- **-1 / reject:** reviewer rejects with a reason and evidence where available.

## Deterministic aggregation
1. Freeze the proposal identifier, version, required reviewer set, and evidence scope.
2. Accept at most one vote per required reviewer for that proposal version.
3. Any valid required-reviewer rejection produces REJECT.
4. Otherwise, any missing vote, abstention, malformed vote, duplicate reviewer, or missing evidence reference produces NEEDS-EVIDENCE.
5. AFFIRM requires every required reviewer to affirm and provide a non-empty evidence reference.
6. Bind the decision to the proposal version and evidence digest. A changed proposal requires a new vote round.
7. Append votes and aggregate decision to `heavenzfire.event.v1`; do not overwrite prior decisions.
8. Merge/deploy remains blocked until the project's independent verification and authorization gates pass.

## Evidence record fields
`proposalId`, `proposalVersion`, `reviewerId`, `verdict`, `evidenceRef`, `evidenceDigest`, `timestamp`, `decisionReason`, `runtimeVersion`.

## Security boundary
The Phase 1 evaluator is a deterministic policy helper only. It does not authenticate reviewer identities, verify signatures, prevent a compromised host from fabricating votes, replicate the ledger, or provide Byzantine fault tolerance. Those protections must be implemented and tested before describing the system as distributed consensus.
