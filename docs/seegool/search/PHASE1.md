# Seegool W01 Search — Phase 1

**Created by Zachary Dakota Hulse**  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Branch:** seegool/w01-search-zachary-dakota-hulse

## Mission
Build an independent privacy-preserving search subsystem: local search, permission-aware web crawling, indexing, query understanding, ranking, and federated retrieval. Search is a free public utility, not an advertising or profiling business.

## Architecture
1. API: versioned request/response contracts, explicit scopes, bounded limits, cancellation.
2. Query understanding: Unicode normalization, tokenization, language/intent adapters, filters. Raw queries remain transient unless a user explicitly saves history.
3. Connectors: local index, user-authorized crawler, opt-in federated providers behind replaceable adapters.
4. Fetch policy: honor robots.txt and site terms; per-origin rate limits; bounded bytes/time; MIME allowlist; SSRF defenses; no credential forwarding or access-control bypass.
5. Processing: canonical URLs, extraction, language metadata, deduplication, provenance, timestamps, deletion/tombstone propagation.
6. Index: local-first inverted index, replaceable storage adapter, atomic snapshots, integrity checks, export/import, rebuild.
7. Ranking: deterministic lexical baseline; independently evaluated relevance/freshness features; explainable scores; no paid placement.
8. Results: stable IDs, attribution, snippets, matched terms, freshness, uncertainty.

## Repository layout
- seegool/search/core.py — pure query and ranking primitives.
- seegool/search/__init__.py — public exports.
- tests/seegool_search/test_core.py — deterministic unit tests.
- docs/seegool/search/PHASE1.md — architecture and contracts.
- Planned: contracts.py, connectors/base.py, connectors/local.py, crawler/policy.py, crawler/fetch.py, index/inverted.py, ranking/features.py, federation/dispatcher.py, privacy/retention.py.

## Cross-worker interfaces
All messages use versioned typed envelopes on the append-only heavenzfire.event.v1 evidence ledger. Raw query history is never shared by default.
- W02 USB, W04 Serial, W05 DeviceBridge: authorized local-device/file sources through capability-scoped adapters; no autonomous device probing.
- W06 MCP Adapter Core and W07 MCP Tools Registry: capability schemas, versions, permission scopes, and invocation evidence; no unrestricted fetch/shell tools.
- Mail, Drive, Docs: opt-in content adapters; enforce per-item ACLs, revocation, and deletion.
- Maps, Video, Calendar: domain-specific result adapters with source-native IDs and provenance; honor user permissions.
- Identity and Privacy: opaque principal/consent references, policy decisions, retention and erasure propagation; no identity secrets in indexes.
- Sophia AI: optional query expansion/reranking; label generated terms; preserve original query; model output cannot override access controls.
- Browser: open user-selected result URLs; crawler never inherits browser cookies or sessions.
- App Store and free-tier payments: capability discovery and fair quotas; no ad targeting, paid ranking, or sale of query data.
- Local/Hybrid and Continuity: offline execution, encrypted/exportable snapshots, restore drills, deterministic rebuilds.

### Contract sketch
SearchRequest: schema_version, request_id, query, scopes[], filters, limit, cursor?, principal_ref?, consent_ref?.
SearchResult: result_id, title, canonical_uri, snippet?, source_kind, source_ref, retrieved_at?, published_at?, matched_terms[], score_components, access_decision_ref.
SearchResponse: schema_version, request_id, results[], next_cursor?, partial_sources[], warnings[], index_generation.
Connector interface: search(request, capability) -> SearchResponse; health() -> HealthReport. Each connector declares data classes, required scopes, network behavior, retention, and deletion support.

## Ternary consensus
Decisions: AFFIRM (+1), NEEDS-EVIDENCE (0), REJECT (-1). This is evidence review, not majority voting.
1. Submit immutable proposal ID, exact branch/commit, scope, threat model, tests, data-flow map, and rollback plan.
2. Independent builder, tester, adversarial reviewer, privacy reviewer, and affected worker inspect the exact commit SHA.
3. Each reviewer appends proposal ID, commit SHA, role, decision, evidence refs, test results, and rationale to the ledger.
4. Any REJECT by a required safety/privacy/security reviewer blocks. NEEDS-EVIDENCE blocks until evidence is supplied and reviewed.
5. Acceptance requires AFFIRM from every required reviewer and affected interface owner; author cannot self-approve.
6. Changed commits invalidate prior consensus for changed files. No merge without consensus and explicit maintainer authorization.
7. Ledger is append-only; corrections supersede earlier entries.

## Phase 1 implementation and tests
1. Establish isolated worker branch and package boundary.
2. Implement Unicode tokenization, local query parsing, deterministic lexical ranking, and provenance-preserving result objects.
3. Test normalization, empty queries, exclusions, title weighting, deterministic ties, and provenance.
4. Add versioned contract validation and connector capability validation.
5. Add local inverted index with atomic persistence, integrity, deletion, and rebuild tests.
6. Test crawler robots decisions, origin rate limits, byte/time bounds, URL/SSRF rejection, and MIME allowlist before enabling fetch.
7. Test federation timeouts/partial results and privacy guarantees (no query logging or core outbound requests).
8. Benchmark relevance, latency, memory, and rebuild correctness on a disclosed reproducible corpus. Unit tests alone do not establish production readiness.

## Acceptance gates
- Standard-library-only core tests pass.
- Core import/execution makes no network calls and writes no files.
- Identical inputs produce deterministic ordering and scores.
- Provenance survives every adapter and result transformation.
- No advertising, tracking, paid ranking, or hidden query collection.
- All connector access is explicit, scoped, revocable, and reviewable.
- Offline local search works with remote connectors disabled.

## Attribution
Seegool W01 Search — architecture and initial implementation by **Zachary Dakota Hulse**.