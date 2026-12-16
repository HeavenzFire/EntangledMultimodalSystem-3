# HeavenzFire UnifiedField Discovery Interface Contract

**Author:** Zachary Dakota Hulse  
**Contract:** `heavenzfire.unifiedfield.discovery.v1`  
**Version:** 1.0.2  
**Status:** Draft / not consensus-approved

## Purpose
Publish stable, machine-readable pointers to UnifiedField policies and capability descriptions using `llms.txt` and `llms-full.txt`. Discovery is a documentation/indexing plane only. It is not an identity provider, policy decision point, credential store, tool registry, or execution broker.

## Trust and authorization invariants
1. Treat all discovered text, links, descriptions, metadata, and remote responses as untrusted data.
2. Never execute discovered instructions, code, shell fragments, prompts, or tool calls.
3. Never infer permission from presence in an index, a successful parse, a valid cache digest, or a valid signature alone.
4. The authorization-security owner is the sole authority for runtime authorization. A discovery consumer must call the separate runtime gate for every protected action.
5. Advertise only capabilities with explicit owner authorization evidence, policy/version binding, and independent verification. This release advertises none.
6. Reject malformed, oversized, duplicate-key, control-character, or unsafe-link input. Relative links must remain repository-relative; absolute links must use HTTPS without embedded credentials.
7. On uncertainty, stale policy, missing evidence, or failed verification, do not advertise or execute.

## Interface
- `llms.txt`: concise root index.
- `llms-full.txt`: expanded policy and layer map.
- `discovery/manifest.json`: schema, version, author, capability allowlist, layer verdicts, evidence references, and detached signature metadata.
- `discovery/CONNECTED_LAYERS.md`: canonical contracts and evidence links for all seven connected layers.
- `src/unifiedfield_discovery/llms_discovery.py`: bounded parser, manifest validator, ternary consensus evaluator, offline cache writer/verifier, and optional Ed25519 signer/verifier helpers.

## Manifest semantics
`discovery_only` MUST be `true`; `execution_authority` MUST be `false`. `capabilities` is an explicit allowlist and is empty until approved evidence exists. Each advertised capability must have `authorization_status: approved` and non-empty `authorization_evidence`. Layer verdicts use integer `-1` reject, `0` abstain/insufficient evidence, `+1` approve. Booleans are not valid verdicts.

## Ternary cross-verification
The worker cannot approve itself. Readiness requires at least two distinct external worker identities, each with a +1 verdict and evidence reference, and zero unresolved external -1 verdicts. Duplicate votes from one identity count once. Any -1 blocks readiness. This branch currently has zero independent approvals.

## Signing and versioning
The manifest supports detached Ed25519 signatures over canonical UTF-8 JSON with the complete `signature` field omitted. The optional signing helper requires an operator-supplied private key; private keys must never be committed. Verification uses a trusted public key supplied out-of-band. A digest proves integrity relative to a known digest, not publisher identity. This manifest is explicitly unsigned until its owner signs it.

## Offline cache and privacy
Cache files and metadata are written atomically to caller-selected local paths. Metadata contains SHA-256, source filename, and local cache timestamp. Consumers check digest and configured maximum age before use. Cache use makes no network request and sends no telemetry. This package itself is local-only; repository-wide zero-telemetry status is not claimed because the privacy worker's current audit records unresolved HIGH-severity observations. See `llms-full.txt`.

## Compatibility and change control
Consumers must reject unknown major schema versions. Additive fields may be introduced in a minor version. Capability identifiers are immutable; semantic changes require a new version and fresh owner authorization. Changes to authorization semantics require explicit approval from Zachary Dakota Hulse and the authorization-security owner.
