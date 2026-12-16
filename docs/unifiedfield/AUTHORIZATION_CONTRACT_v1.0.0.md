# HeavenzFire UnifiedField Authorization Interface Contract v1.0.0
**Author / owner:** Zachary Dakota Hulse  
**Status:** Draft implementation contract; not independently approved.

## Security invariants
1. Default deny: absence of a grant is a rejection.
2. Ternary decision: `-1` reject, `0` abstain/insufficient evidence, `+1` approve.
3. The enforcement point permits only `+1`; abstention is never treated as approval.
4. Grants are HMAC-SHA256 authenticated, time-bounded, and bound to one principal, device, tool, capability, and resource.
5. Revocation is checked locally on every authorization attempt.
6. Every accepted request consumes a caller-supplied unpredictable nonce (minimum 16 characters); re-use is rejected.
7. No network, telemetry, remote policy fetch, or continuous internet dependency exists in this layer.
8. Clock uncertainty, missing identity, malformed data, unavailable local policy state, or insufficient evidence must fail closed.

## Python API
- `Principal(principal_id, device_id, tool_id)`
- `LocalGrantAuthority(key: bytes, clock=time.time)`
- `issue(principal, capability, resource, ttl_seconds) -> opaque_token`
- `revoke(grant_id) -> None`
- `authorize(AuthorizationRequest, token) -> Decision`
- `PolicyDecisionPoint.decide(request, token|None) -> Decision`
- `PolicyEnforcementPoint.enforce(request, token|None) -> Decision` (raises `DeniedError` unless verdict is +1)

The signing key is local secret material (minimum 32 bytes), provisioned and protected by the host. This module intentionally does not persist keys, grants, revocations, or nonce state; production deployments MUST provide an encrypted, atomic, durable local state adapter before restart-safe revocation/replay guarantees can be claimed.

## Inter-layer contract
| Consumer layer | Required integration |
|---|---|
| llms.txt discovery | Discovery metadata is public/untrusted; never grants execution authority. |
| Semantic capability map | Map capability identifiers to canonical resource scopes; unknown mappings deny. |
| Owned WebMCP registry | Each tool invocation supplies immutable tool identity and requests a scoped grant. |
| AI discovery / authorized execution | Discovery is separate from execution; execution passes through PEP. |
| Verification | Test signature, expiry, identity, scope, revocation, replay, abstention and fail-closed behavior. |
| Privacy | No telemetry, external policy lookup, or disclosure of principals/grants. |
| Ethernet resilience | Network loss does not bypass local checks; unavailable local state denies. |

## Required request envelope
```json
{
  "version": "1.0.0",
  "principal": {"principal_id": "…", "device_id": "…", "tool_id": "…"},
  "capability": "namespace:verb",
  "resource": "canonical-resource-id",
  "nonce": "at-least-16-unpredictable-characters",
  "grant": "opaque-local-token"
}
```

## Compatibility and change control
- Contract version follows semantic versioning.
- Breaking changes require a major version and coordinated consumer review.
- Consumers MUST preserve unknown verdicts as non-approval.
- No worker may self-approve this layer. Independent reviewers record signed/attributed `-1/0/+1` evidence in the shared evidence ledger.
- Ready requires at least two independent connected-layer `+1` verdicts and zero unresolved `-1` verdicts.
- Approval does not authorize merge; Zachary Dakota Hulse retains merge authority.
