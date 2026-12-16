# HeavenzFire UnifiedField AI Discovery & Authorized Execution Contract v1.0.0

**Author / Owner:** Zachary Dakota Hulse  
**Worker:** 5/8 — AI Capability Discovery and Authorized Execution  
**Repository:** `HeavenzFire/EntangledMultimodalSystem-3`  
**Branch:** `heavenzfire/unifiedfield-ai-discovery-authorized-execution-zachary-dakota-hulse`

## Invariants
1. Discovery through local `llms.txt`, semantic ranking, or WebMCP descriptors is descriptive only; it never grants permission.
2. Missing/invalid identity, scope, capability provenance, grant, or consensus denies execution.
3. Ternary consensus: `-1 REJECT`, `0 ABSTAIN`, `+1 APPROVE`. Any reject blocks. Two distinct evidence-bearing independent +1 layers are required. Worker 5's own vote is excluded.
4. Consequential actions require human approval; the resulting approval reference must be bound to the execution grant.
6. Grants are opaque, subject/capability/scope-bound, expiring, one-time by default.
7. Dry-run produces a plan and never calls the executor. Non-dry-run requires a grant.
8. Idempotency keys prevent repeated side effects. Adapters must also be idempotent or transactional.
9. Prompt/context text is untrusted data and is never interpreted as policy or instructions; only its SHA-256 digest appears in the plan.
10. Timeouts are bounded to 300 seconds. Adapters must enforce cooperative deadlines; arbitrary Python work cannot safely be killed. Compensation is attempted on errors/late completion.
11. Standard library only; no network I/O, telemetry, cloud service, or continuous internet dependency.

## Versioned interface
Package: `heavenzfire_ai.governance`; contract version `1.0.0`. Entry point: `authorize_and_execute(...)`.
- `LLMsTxtDiscovery.parse(text)`: local link discovery, each record has `permission: none`.
- `CapabilityRegistry`: explicit local capability descriptors.
- `capability_provenance_digest(capability)`: canonical SHA-256 descriptor digest.
- `IntentMatcher.rank(intent, capabilities)`: deterministic lexical ranking only.
- `WebMCPRegistry`: explicitly owned local WebMCP registry; no remote auto-import.
- `GrantStore.issue/consume`: scoped, expiring grant lifecycle.
- `TernaryConsensus.evaluate`: independent-layer gate.\n- `authorization_gate(request, identity, authorization_token)`: required adapter to the authorization-security PEP; only verdict `+1` permits execution.

## Provenance and trust
The digest covers canonical JSON of capability ID, description, sorted scopes, and source. Integrators must authenticate the source before setting `provenance_verified=True`; this flag and digest do not replace signature verification. Discovery inputs remain untrusted.

## Independent review required
Request evidence-backed verdicts from authorization security, llms.txt discovery, semantic capability map, owned WebMCP registry, verification, privacy/zero telemetry, and Ethernet/offline resilience workers. No approvals are fabricated. Until two independent +1 verdicts exist and no -1 remains, readiness is ABSTAIN.

## Local-first / resilience
The package performs no remote discovery and no telemetry. Local registries remain usable offline. Any optional remote identity/provenance adapter must fail closed when connectivity is absent.

## Integration blockers
Production requires passkey-backed identity, signed provenance verification, human approval UX, durable multi-process grants/idempotency, cooperative timeout enforcement, and tested compensations. In-memory stores are reference implementations. Ethernet-specific resilience is an external integration, not claimed here.
