# HeavenzFire UnifiedField Semantic Capability Map — Interface Contract v1.0.0

**Author and project owner:** Zachary Dakota Hulse  
**Contract ID:** `heavenzfire.unifiedfield.semantic-capability-map`  
**Version:** `1.0.0`  
**Implementation:** `src/unifiedfield/semantic-capability-map.js`  
**Canonical data:** `unifiedfield/semantic-capability-map/v1/capabilities.json`  
**JSON Schema:** `unifiedfield/semantic-capability-map/v1/schema.json`

## 1. Security boundary

This map is descriptive metadata. It MUST NOT make authorization decisions, mint credentials, grant scopes, dispatch tools, invoke WebMCP, execute code, or mutate network state. A consumer MUST obtain authorization from the designated authorization-security layer and MUST independently verify execution results. Capability metadata is not a grant, token, policy decision, or proof of permission.

All descriptors declare `delegation: forbidden`. Scope names and scope ceilings describe declared intent only; they are not enforced permissions.

## 2. Canonical descriptor

Each capability has a globally unique, stable `uf.*` canonical ID; semantic version validated against the versioned JSON Schema; human-readable name and meaning; semantic type; typed inputs and outputs; declared side effects; risk class (`low | moderate | high | critical` prerequisite and dependency IDs; descriptive authorization scope requirements and ceiling; aliases; and graph-root metadata (`entrypoint` / `standalone`).

The canonical scope convention is colon-delimited: `<namespace>:<verb>` or `<namespace>:<resource>:<verb>` (for example, `capability-map:read` and `ethernet:link:read`). Scope labels are descriptive metadata and do not themselves grant permission. The authorization binding passes the canonical capability ID, a caller-supplied canonical resource ID, and declared scope claims to the authorization-security Policy Enforcement Point; unknown mappings deny. The map never produces the authorization decision.

Canonical IDs are immutable identifiers. Meaning changes require a version increment and review; breaking changes require a major version. Additive optional fields or capabilities require a minor version. Editorial corrections that do not alter semantics require a patch version. Removed IDs MUST remain represented by an explicit deprecated/tombstone record in a future migration contract; IDs MUST NOT be silently reused.

## 3. Semantic and alias rules

Semantic types are declared from the contract vocabulary: `string`, `boolean`, `integer`, `number`, `object`, `array`, `bytes`, `uri`, `timestamp`, `capability-id`, `scope-id`, `evidence-ref`, `network-interface`, and `decision-record`.

Aliases are discovery conveniences only. The v1 catalogue explicitly maps W08 identifiers `ethernet.link.inspect`, `ethernet.route.inspect`, `ethernet.dns.resolve_cached`, `ethernet.continuity.checkpoint`, and `ethernet.mesh.reconcile` to their canonical `uf.resilience.ethernet.*` IDs. Test-fixture identifiers such as `heavenzfire.text.echo`, `notes.read`, and `account.delete` are not silently promoted; unknown external identifiers return `not_found` until an owner-reviewed explicit mapping is added. Normalize with Unicode NFKC, trim, lowercase using en-US, and collapse whitespace/underscore/hyphen runs. Alias collisions across canonical IDs are validation errors; ambiguous aliases MUST return an ambiguous result, never select a winner. Consumers MUST persist canonical IDs, not aliases.

## 4. Graph model and validation

Edges are directed from a capability to each prerequisite/dependency. Validation rejects:
- duplicate or malformed canonical IDs;
- invalid versions, missing semantic fields, or invalid risk classes;
- missing prerequisite/dependency references;
- dependency cycles;
- unreferenced non-entrypoint/non-standalone capabilities;
- duplicate normalized names or aliases;
- alias/canonical-ID collisions; and
- privilege-escalation paths where a dependency's declared required scopes exceed its parent's declared scope ceiling.

These checks are structural diagnostics, not authorization enforcement. Graph traversal and index ordering are deterministic.

## 5. Local indexing and search

The implementation uses only Node.js built-ins. It performs no network requests, telemetry, analytics, remote model calls, or background synchronization. Index records are sorted by locale-independent canonical ID code-point order and retain typed inputs/outputs, side effects, dependencies, and descriptive scope metadata. Search uses locale-independent Unicode lowercase normalization and sorts equal-score results by canonical ID. Empty queries return no results. Search is descriptive and returns metadata only.

## 6. Integration interface contract

| Worker layer | Required semantic integration |
|---|---|
| Authorization security | Pass the canonical `uf.*` ID as the capability claim and a caller-supplied canonical resource ID to the local PEP. Declared scope labels remain descriptive. Unknown mappings deny. |
| `llms.txt` discovery | Publish stable canonical IDs, contract version, and local documentation references. Discovery is not a grant. The catalogue is not an advertisement allowlist; `llms.txt` must keep its executable capability allowlist empty until the authorization owner supplies current approval evidence. |
| Owned WebMCP registry | `capability.semantic_id` must resolve to a canonical `uf.*` ID; bind it to typed schemas and explicit permission scopes. The registry test fixture `heavenzfire.text.echo` is intentionally unresolved until an owner-reviewed mapping is added. |
| AI discovery / authorized execution | `Capability.capability_id` must use a canonical `uf.*` ID; lexical ranking is advisory, and execution must pass the authorization-security PEP. Test-fixture IDs `notes.read` and `account.delete` are not implicitly mapped. |
| Verification | Verify schema conformance, provenance, execution result, and independent verdict evidence. |
| Privacy | Preserve local-first operation, no telemetry, no extraction, and no network requirement for map lookup. |
| Ethernet resilience | Five explicit aliases map W08 P01–P05 identifiers to `uf.resilience.ethernet.*` canonical IDs. P01–P03 are read-only; P04/P05 declare local-state writes. WAN loss never changes authorization. |

## 7. Ternary consensus and readiness

Verdicts are `-1 reject`, `0 abstain/insufficient evidence`, and `+1 approve`. Each verdict must identify a distinct connected layer, reviewer identity, contract version, evidence reference, and rationale. The map worker MUST NOT self-approve. Readiness requires at least two independent +1 verdicts from connected layers and zero unresolved -1 verdicts. Missing reviews and abstentions leave status pending. No approval is inferred from a successful local test.

## 8. Evidence and ledger interoperability

The evidence manifest records artifact hashes, validation/test evidence, and review status. The inspected verification worker contract defines the current record envelope as `heavenzfire.evidence.v1`: monotonic sequence, unique event ID, actor/author, timestamp, previous hash, payload, and SHA-256 record hash. Optional Ed25519 attestations are supported. This worker publishes a manifest only; it does not write to or mutate the ledger. Compatibility with any legacy `heavenzfire.event.v1` format remains unverified. Evidence entries must be append-only; corrections reference prior evidence rather than silently overwriting it.

## 9. Tests

Run from repository root:

```bash
npx jest test/unifiedfield/semantic-capability-map.test.js --runInBand
```

Tests cover schema metadata, non-authoritative discovery/authorization invariants, deterministic local indexing/search, explicit Ethernet alias resolution, unknown-ID rejection, cycle detection, orphan references/capabilities, ambiguous meanings/aliases, privilege-escalation paths, malformed IDs/versions, and input immutability.

**Authorship:** Zachary Dakota Hulse
