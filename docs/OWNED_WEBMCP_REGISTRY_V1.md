# HeavenzFire UnifiedField Owned WebMCP Tool Registry — Interface Contract v1.0.0

**Author and owner:** Zachary Dakota Hulse  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Worker:** 4/8 — Owned WebMCP Tool Registry  
**Status:** implementation contract; independent cross-layer approval pending.

## Security model

This first-party registry is local-first. Discovery, indexing, listing, metadata parsing, and llms.txt publication are informational only. None grants execution authority. Unsigned, unpinned, unapproved, revoked, quarantined, or unverifiable tools fail closed.

The library makes no network calls, telemetry, analytics, remote key lookups, or continuous-internet checks. The runtime must enforce the returned sandbox envelope; this registry does not itself create an operating-system sandbox or launch tool code.

## Versioned signed manifest

Each immutable tool_id@version manifest includes tool identity/version, owner and provenance, signer key ID, detached Ed25519 signature over canonical UTF-8 JSON (signature field omitted), semantic capability ID, schema version and SHA-256 pin, explicit permission scopes, sandbox declaration, and local dependency paths with SHA-256 pins.

Ed25519 verification uses the optional cryptography package. If unavailable, verification fails closed. Public keys must already exist in the local trusted-signer set; discovery cannot add trust anchors.

## API

- Registry(root, trusted_signers, approval_layers, signature_verifier=None)
- register(manifest): verifies all manifest trust properties and stores immutable manifest in pending state.
- record_verdict(tool_id, version, layer_id, verdict, evidence_ref): records -1, 0, +1 from configured independent layers.
- authorize_execution(tool_id, version, requested_scope, arguments): rechecks authorization, scope, schema digest, dependency integrity, and supported argument constraints; returns an execution envelope.
- revoke(tool_id, version, reason) and quarantine(tool_id, version, reason): immediately deny execution.

The caller must enforce the sandbox profile (CPU, memory, filesystem, process and network controls) before invoking a tool. The registry returns an authorization envelope, not an execution primitive.

## Ternary consensus

- -1: reject and quarantine.
- 0: abstain; no approval credit.
- +1: approve.
- Ready requires +1 from at least two distinct configured layers and no -1.
- One layer cannot increase quorum by repeating its verdict.
- This worker does not self-approve. Independent connected-worker verdicts have not yet been supplied.

## Connected-layer interface contract

| Layer | Required integration |
|---|---|
| Authorization security | Independently verify scopes, revocation, deny-by-default and submit its own verdict. |
| llms.txt discovery | Publish descriptive metadata only; never imply listing confers trust. |
| Semantic capability map | Validate stable semantic IDs and reject capability/schema mismatch. |
| AI discovery / authorized execution | Discovery returns candidates; execution must consult registry and enforce sandbox envelope. |
| Verification | Independently test signatures, schema pins, dependency hashes, quorum, revocation and replay resistance. |
| Privacy | Verify no telemetry, external key fetch, network access or data egress. |
| Ethernet resilience | Verify registry decisions remain available offline; network loss never relaxes checks. |

## Evidence and limitations

The local evidence.jsonl records registration, verdicts, authorization, quarantine and revocation. It is append-only by convention, not cryptographically signed or hash-chained. Production should add tamper-evident ledger chaining/signatures and atomic durable writes.

The implementation validates a security-focused JSON Schema subset (required fields, properties, primitive types and additionalProperties=false), not the complete JSON Schema standard. Runtime sandbox enforcement is external. Both limitations require independent verification or explicit acceptance before production readiness.

All trust anchors, manifests, dependencies, approvals and evidence are local. Missing state, key material, dependency bytes or verification capability causes denial.

**Authorship:** Zachary Dakota Hulse.
