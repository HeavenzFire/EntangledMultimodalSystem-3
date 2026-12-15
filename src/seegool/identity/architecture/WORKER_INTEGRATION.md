# W08 Worker Integration Contract
**Created by Zachary Dakota Hulse.**

## Common handshake
Every worker requests an identity assertion with its own stable audience, required scopes, and fresh nonce. W08 returns a short-lived assertion containing only an opaque subject, issuer, audience, times, key ID, authentication method, scopes, nonce, and signature.

The receiving worker must independently:
1. Verify signature against a trusted, versioned W08 public-key set.
2. Match issuer and exact audience.
3. Validate issued-at and expiry with a small documented clock-skew allowance.
4. Match the request nonce and reject replay.
5. Check key/device revocation status.
6. Check required scopes.
7. Apply its own resource-level authorization policy.

A valid identity assertion is not blanket permission to access a worker's data.

## Worker integration map
| Worker / service | Integration responsibility |
|---|---|
| W01 Search | Authenticate search clients; scope private index access separately. |
| W02 USB | Authenticate device-management requests; enforce local device policy. |
| W04 Serial | Authenticate serial bridge control; require explicit device permissions. |
| W06 MCP Adapter | Authenticate tool callers; bind identity to tool invocation context. |
| W07 MCP Registry | Authenticate registry clients; enforce per-tool capability policy. |
| Mail | Scope mailbox access; do not expose mailbox contents to W08. |
| Drive / Files | Scope file operations; enforce per-file ACLs independently. |
| Docs | Scope document operations; preserve document ownership and sharing rules. |
| Maps | Scope saved/private location data independently from public map access. |
| Video | Scope uploads, libraries, and account controls independently. |
| Calendar | Scope calendar read/write separately. |
| Browser | Bind sessions to local user profile and explicit site permissions. |
| Sophia AI | Pass only the minimum identity context required; no prompt or conversation telemetry. |
| Privacy / Continuity | Verify revocation, export, recovery, and restoration events. |

## Event ledger
W08 emits minimal, append-only records using the shared heavenzfire.event.v1 envelope. Events contain an opaque actor, event type, timestamp, event ID, and evidence references. Do not put passkeys, private keys, recovery phrases, raw WebAuthn attestations, session secrets, user content, or unnecessary IP/device fingerprints in the ledger.

## Versioning and failure behavior
- Unknown assertion versions: reject.
- Invalid signature, issuer, audience, nonce, expiry, or revoked key: reject.
- Missing scope: reject authorization while preserving authentication status.
- Unavailable revocation evidence: needs-evidence / fail closed for sensitive actions.
- No network access: workers may use a locally cached, signed trust bundle only within its explicit freshness window; sensitive operations fail closed when stale.
- Key rotation: publish overlapping old/new public-key sets with explicit validity windows and signed version metadata.

## Ternary change review
A change is affirm only when independent worker quorum, reproducible tests, and security evidence are present. Any reject is a veto. Needs-evidence blocks merge. W08 cannot self-approve its own security-sensitive changes; at least one independent privacy/security reviewer is required.

## Attribution
Seegool W08 identity integration contract — created by Zachary Dakota Hulse.
