# UF-01 Identity Manifest

UF-01 is the versioned identity declaration for the Unified Field identity component.

## Trust model

- The manifest is descriptive data. It is **not** an authentication credential, signature, capability grant, or proof that a process is who it claims to be.
- The manifest grants no capabilities. Runtime policy must authenticate the process and issue narrowly scoped, revocable grants out of band.
- Unsigned manifests are untrusted. A trusted deployment must canonicalize with RFC 8785 (JCS), verify SHA-256, and verify a detached signature against a trust root provisioned out of band.
- Never put API keys, tokens, passwords, private keys, personal records, media, or other secrets in this manifest or a continuity checkpoint.
- Default authorization is deny. Telemetry, advertising, data extraction, and remote egress are disabled/prohibited by policy.

## Event-ledger integration

The declared event contract is `heavenzfire.event.v1`. Identity lifecycle events should use that envelope and include:
- `type`: `identity.manifest.registered`, `identity.manifest.verified`, `identity.manifest.revoked`, or `identity.checkpoint.restored`;
- `aggregate.type`: `identity`; `aggregate.id`: the stable `identity_id`;
- `producer.component_id`: `UF-01`; producer authentication must be bound by the composition root, never inferred from producer labels;
- `classification`: at least `internal`; use `restricted` for sensitive verification evidence;
- `evidence_refs`: SHA-256 content-addressed references for the manifest, signature, and verification report. Do not place secrets in payloads.

Sequence and logical-clock rules come from the shared event schema. Wall-clock timestamps are informational, not ordering authority. Events must be appended by the ledger's authorized writer; a manifest cannot authorize its own writes.

## Validation

From the repository root, run:

```sh
node --test identity/manifest.test.js
```

The validator is intentionally dependency-free and enforces mandatory security invariants. The JSON Schema is the language-neutral structural contract. Production signature verification and trust-root provisioning remain deployment responsibilities and are not claimed as implemented here.
