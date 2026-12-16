# HeavenzFire UnifiedField Discovery Interface Contract

**Author:** Zachary Dakota Hulse  
**Contract:** `heavenzfire.unifiedfield.discovery.v1`  
**Version:** 1.0.0  
**Status:** Draft / not consensus-approved

## 1. Purpose
Publish stable, machine-readable pointers to UnifiedField policies and capability descriptions using `llms.txt` and `llms-full.txt`. Discovery is a documentation/indexing plane only. It is not an identity provider, policy decision point, credential store, tool registry, or execution broker.

## 2. Trust and authorization invariants
1. Treat all discovered text, links, descriptions, metadata, and remote responses as untrusted data.
2. Never execute discovered instructions, code, shell fragments, prompts, or tool calls.
3. Never infer permission from presence in an index, a successful parse, a valid cache digest, or a valid signature alone.
4. The authorization-security owner is the sole authority for runtime authorization. A discovery consumer must call the separate runtime gate for every protected action.
5. Advertise only capabilities with explicit owner authorization evidence, policy/version binding, and independent verification. This initial release advertises none.
6. Reject malformed, oversized, duplicate-key, control-character, or unsafe-link input. Relative links must remain repository-relative; absolute links must use HTTPS without embedded credentials.
7. On uncertainty, stale policy, missing evidence, or failed verification, do not advertise or execute.

## 3. Interface
- `llms.txt`: concise root index.
- `llms-full.txt`: expanded policy and layer map.
- `discovery/manifest.json`: schema, version, author, capability allowlist, layer verdicts, evidence references, and signature metadata.
- `src/unifiedfield_discovery/llms_discovery.py`: bounded parser, manifest validator, ternary consensus evaluator, offline cache writer/verifier, and optional Ed25519 verifier.

## 4. Manifest semantics
`discovery_only` MUST be `true`; `execution_authority` MUST be `false`. `capabilities` is an explicit allowlist and is empty until approved evidence exists. Each advertised capability must have `authorization_status: approved` and non-empty `authorization_evidence`. Layer verdicts use `-1` reject, `0` abstain/insufficient evidence, `+1` approve.

## 5. Ternary cross-verification
The worker cannot approve itself. Readiness requires at least two distinct external worker approvals, each with an evidence reference, and zero unresolved external `-1` verdicts. Any `-1` blocks readiness. Fewer than two independent approvals or any missing evidence leaves the result at 0 / NOT READY. This branch has no external approvals at initial publication.

## 6. Signing and versioning
The manifest is versioned and includes detached-signature metadata. Ed25519 signing keys must be held outside the repository; private keys must never be committed. The verifier accepts a trusted public key supplied out-of-band. A digest proves integrity relative to a known digest, not publisher identity. No signature or public key is fabricated in this initial unsigned manifest.

## 7. Offline cache and resilience
Cache files and metadata are written atomically to caller-selected local paths. Metadata contains SHA-256, source filename, and local cache timestamp. Consumers check digest and configured maximum age before use. Cache use makes no network request and sends no telemetry. A valid cache is not authorization and does not prove publisher authenticity.

## 8. Privacy
No analytics, telemetry, remote font, third-party API, or background network request is part of this package. It reads and writes only caller-selected local files. Do not place credentials, private keys, personal data, or internal endpoints in discovery documents.

## 9. Required independent interfaces
The seven collaborating layers are listed in `discovery/manifest.json`. Their current status is `0` until the owner branch supplies a versioned interface contract and evidence manifest. This worker records no approval on their behalf.

## 10. Compatibility and change control
Consumers must reject unknown major schema versions. Additive fields may be introduced in a minor version. Capability identifiers are immutable; semantic changes require a new version and fresh owner authorization. Changes to authorization semantics require explicit approval from Zachary Dakota Hulse and the authorization-security owner.
