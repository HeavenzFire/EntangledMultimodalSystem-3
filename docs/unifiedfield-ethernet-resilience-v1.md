# HeavenzFire UnifiedField Ethernet Resilience Interface Contract v1.0.0

**Author and owner: Zachary Dakota Hulse**  
**Worker: Permanent Worker 8/8 — Ethernet Resilience P01–P05**  
**Status: draft for independent verification; not production authorization approval**

## Contract invariants

1. Local authorization is authoritative. Link, route, DNS, and mesh health are inputs only; no guard can grant, widen, or infer authorization.
2. WAN loss MUST NOT disable locally authorized operations or reduce authorization checks.
3. No telemetry, remote health reporting, mandatory cloud resolver, remote policy fetch, or continuous internet dependency.
4. Unknown or missing evidence returns ternary ABSTAIN (0), not implicit approval.
5. Recovery actions are advisory by default. Route changes, interface resets, DNS changes, peer trust changes, and external tool execution require a separately authorized controller.
6. No automatic peer enrollment. Trust roots and authorization epochs are locally provisioned.
7. Queue replay is idempotent and bound to the original authorization fingerprint; changed policy/principal context requires reauthorization.

## Versioned Python interface

Package: `src.unifiedfield_ethernet`  
Runtime: Python 3.10+; standard library only.  
Verdicts: `REJECT=-1`, `ABSTAIN=0`, `APPROVE=1`.

| Guard | Public interface | Required behavior |
|---|---|---|
| P01 LinkGuard | `LinkGuard.evaluate(...)` | Link up, flap threshold, speed, full duplex, physical path |
| P02 RouteGuard | `RouteGuard.evaluate(...)` | Route presence, reachability, loop-free path, pinned gateway |
| P03 DNSGuard | `DNSGuard.evaluate(...)`; `DNSCache` | Trusted resolver, TTL cache, offline lookup, rebinding scope |
| P04 ContinuityGuard | `enqueue`, `checkpoint`, `resume`, `pending` | Idempotent local queue, checkpoint, authorization continuity |
| P05 MeshGuard | `admit_peer`, `reconcile` | Existing peer trust, injected signature verifier, idempotent partition merge |

## Cross-layer interface contract

| Connected layer | Integration boundary | Required proof |
|---|---|---|
| Authorization security | Guards consume immutable authorization fingerprint; never mint permissions | Same principal, policy epoch and capability digest before/after WAN loss |
| llms.txt discovery | Advertise package, contract version, offline behavior and test command | Local file discovery; no remote dependency |
| Semantic capability map | Publish five named capabilities and their read-only/advisory effects | Capability IDs match implementation and registry |
| Owned WebMCP registry | Register only read-only status and explicit authorized recovery proposals | No unauthenticated mutation or implicit network write |
| AI discovery / authorized execution | AI may inspect guard evidence; execution requires existing authorization gate | Deny-by-default tool invocation and offline local policy |
| Verification | Independent test and threat review; worker cannot approve itself | Two independent +1 verdicts, no unresolved -1 |
| Privacy | No outbound events, analytics, tracking identifiers or hidden DNS fallback | Static audit plus packet-capture test in deployment environment |

## Evidence schema

Every evidence record uses: `schema_version`, `worker`, `author`, `guard`, `finding`, `evidence`, `dependencies`, `affected_workers`, `verdict`, `reviewer`, `timestamp`, `quality_gates`, `risks`, `verification_status`. Evidence must be reproducible and must not include secrets, payload contents, or personally identifying network data.

## Safety and scope

This package evaluates supplied observations; it does not itself inspect Windows/Linux adapter state or mutate network configuration. OS-specific collectors, packet capture, hardware link diagnostics, DHCP/DNS resolver pinning, persistent encrypted queue storage, and cryptographic key management require separate audited adapters. The signature verifier is injected and must be backed by an independently reviewed cryptographic implementation.

**Authorship:** Zachary Dakota Hulse.
