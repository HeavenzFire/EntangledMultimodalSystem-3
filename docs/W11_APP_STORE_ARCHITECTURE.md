# W11 — Seegool Sovereign App Store

**Creator:** Zachary Dakota Hulse  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Branch:** seegool/w11-app-store-zachary-dakota-hulse

## Purpose

Provide free, user-controlled application discovery and distribution. No advertising,
telemetry, behavioral profiling, hidden install paths, mandatory commissions, or
subscription gates. Sideloading remains a first-class path.

## Architecture boundaries

1. Catalog: search and display signed metadata; catalog ranking never implies trust.
2. Repository: content-addressed manifests and immutable artifact references.
3. Review: public evidence, reviewer identity, scope, timestamp, and ternary decision.
4. Build verification: compare independently reproduced output digests.
5. Publisher identity: verify publisher keys through W08 identity interfaces.
6. Installer: explicit local user authorization; least privilege; dry-run plan.
7. Update/rollback: staged updates, retained prior version, verified rollback.
8. Sideload: accept independent repository or local artifact sources under the same
   signature, digest, permission, and consent checks.

A publisher signature proves control of a signing key, not that software is safe.
A review approval proves only that the declared review process passed. Neither
replaces the user's installation decision.

## Suggested repository layout

- seegool_app_store/ — dependency-free domain models and policy interfaces
- tests/ — deterministic unit, property, integration, and adversarial tests
- schemas/ — versioned JSON schemas for manifests, repository metadata, and reviews
- docs/ — threat model, protocol, review policy, reproducible-build procedure
- fixtures/ — synthetic manifests, signatures, and hostile package samples
- tools/ — offline verification and repository maintenance commands

## Worker integration contracts

| Worker | W11 integration |
|---|---|
| W01 Search | Query catalog metadata; no private install history or tracking |
| W02 USB | Optional offline package import/export; user-authorized device access |
| W04 Serial | No direct dependency; optional hardware-package transport |
| W06 MCP Adapter | Expose typed, permission-scoped store operations |
| W07 MCP Registry | Publish tool/package capability metadata and schema versions |
| W08 Identity | Publisher key ownership, passkey-backed approval, key rotation/recovery |
| Drive/Files | User-selected package and manifest storage; integrity-preserving sync |
| Docs | Review reports, provenance and build attestations |
| Maps/Video/Calendar/Mail | Optional app metadata integrations only; no privileged access by default |
| Sophia AI | Explain metadata and review evidence; never autonomously approve or install |
| Browser | Browse repository pages; no silent download or install |
| Privacy | Threat model, data minimization, no telemetry verification |
| Local/Hybrid | Offline catalog/cache and opt-in peer repository replication |
| Continuity | Signed snapshots, recovery manifests, rollback and export |

All integrations use versioned local interfaces and explicit capabilities. No worker
receives installation authority merely by being connected.

## Ternary consensus protocol

Each required worker emits exactly one signed vote for a specific change digest:

- affirm: reviewed the exact artifact/change and supports it.
- needs-evidence: cannot affirm yet; missing or conflicting evidence is recorded.
- reject: identifies a concrete blocking defect or policy violation.

Decision rules:
- Any reject => REJECT.
- Missing vote, duplicate vote, unexpected voter, or any needs-evidence => NEEDS_EVIDENCE.
- ACCEPT only when every required worker has exactly one affirm for the same
  immutable change digest and all evidence references resolve.
- No merge or release on NEEDS_EVIDENCE or REJECT.
- Re-votes create new append-only ledger events; prior votes are never overwritten.

Ledger event minimum fields: event_id, schema_version, change_digest, worker_id,
decision, evidence_digest, rationale, created_utc, signature, and author
(Zachary Dakota Hulse).

## Initial implementation status

Implemented in this phase:
- immutable artifact and application manifest models
- review-record validation
- deterministic ternary consensus evaluator
- unit tests for unanimity, missing evidence, rejection, duplicate votes, and unexpected reviewers

Not yet implemented: cryptographic signature verification, package sandboxing,
reproducible-build workers, network repository protocol, installer, UI, and ledger
transport. These must not be represented as production-ready until independently tested.
