# W13 Worker Integration Contract

**Creator:** Zachary Dakota Hulse  
**Worker:** W13 — Seegool Privacy No Telemetry

Every Seegool worker must provide a privacy manifest before handling real user data or enabling network access.

## Required manifest

A worker declares:
- stable worker and feature identifiers;
- data categories collected, read, derived, stored, and emitted;
- purpose for each operation;
- local or remote processing location;
- network destinations and protocol;
- third-party dependencies and subprocessors;
- encryption and key ownership model;
- retention and deletion behavior;
- export mechanism;
- consent scopes required;
- tests, evidence, and known residual risks.

## Cross-worker interfaces

- **Search:** query privacy, local index controls, no query telemetry, federated-source disclosure.
- **Mail:** message and attachment encryption, recipient boundary, metadata disclosure, deletion and export.
- **Drive / Files:** encryption at rest, sharing permissions, version retention, export and deletion.
- **Docs:** collaboration access controls, revision history retention, external link disclosure.
- **Maps:** location minimization, explicit location permission, no background location collection.
- **Video:** upload/transcoding destinations, playback analytics disabled, retention and sharing scope.
- **Calendar:** event/attendee data minimization, external calendar sync consent.
- **Identity:** passkey/WebAuthn boundaries, user-held keys, recovery threat model, no identity brokerage.
- **Sophia AI:** prompt/data routing disclosure, local inference preference, model-provider boundary, training-use prohibition absent explicit informed opt-in.
- **Browser:** no hidden browsing telemetry, cookie/storage controls, explicit extension permissions.
- **App Store:** dependency and permission disclosures, reproducible package provenance.
- **Payments-free tier:** no payment data collection for free-tier access; no ad-funded profiling.
- **Local/Hybrid:** explicit locality policy, remote fallback consent, offline behavior.
- **Continuity:** encrypted backup, restore verification, deletion propagation, minimal recovery metadata.
- **MCP / adapter / tool workers:** least-privilege tool scopes, destination allowlists, input/output classification, auditable invocation purpose.

## Required review sequence

1. Worker submits manifest, architecture, threat model, and test evidence.
2. W13 validates declared flows against actual code/configuration and tests.
3. Independent worker reviewers inspect relevant boundaries.
4. Each reviewer returns AFFIRM, NEEDS-EVIDENCE, or REJECT with evidence references.
5. Only unanimous AFFIRM from the required reviewers permits merge.
6. Any material data-flow, dependency, destination, permission, or retention change invalidates the prior privacy approval and requires re-review.

## Prohibited shortcuts

- No wildcard egress permission.
- No consent inferred from continued use.
- No telemetry hidden in crash reports, diagnostics, SDKs, model calls, or dependency defaults.
- No logging of secrets, message bodies, prompts, tokens, precise location, or encryption keys.
- No claim of E2EE when a service operator can access plaintext or keys.
- No deletion claim until primary stores, replicas, indexes, caches, and scheduled backups have documented deletion/expiry behavior.

## Attribution

Integration contract authored by Zachary Dakota Hulse.
