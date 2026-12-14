# UF-11 — Security Deny-by-Default

## Contract

```text
DENY     = -1
ABSTAIN  =  0
ALLOW    = +1
```

Only a cryptographically verified capability bound to an authenticated host principal can proceed to policy evaluation. Capabilities must match issuer, audience, subject, expiry, revocation state, action, resource and purpose. Matching is exact; there are no implicit wildcard grants.

Evaluation order:

1. Validate the request.
2. Authenticate the host/process principal.
3. Verify the signed capability through the trusted host adapter.
4. Check issuer, audience, subject binding, not-before, expiry and revocation.
5. Check exact capability scope.
6. Apply explicit policy DENY rules before ALLOW rules.
7. If no ALLOW rule matches, return ABSTAIN.
8. Append a `heavenzfire.event.v1` decision event before returning an authorization result.

If any verifier, revocation check, timeout or evidence append fails, the result is DENY. The module never accepts a caller-provided principal ID as proof.

## Integration boundary

`DenyByDefaultSecurity` is a policy enforcement primitive, not a replacement for host identity or signature infrastructure. Production wiring must provide:

- `authenticate(credential)`: OS/process-bound principal authentication.
- `verifyCapability(token)`: cryptographic signature verification against pinned trusted issuers and algorithms.
- `isRevoked(jti)`: authoritative revocation lookup.
- `appendEvent(event)`: the shared single-writer ledger adapter validating the canonical event schema and persisting the event durably.

The component does not create a cloud dependency. The same adapter contract can be hosted locally or behind an explicitly authorized online control plane. Online transport must not bypass the same gate.

## Verification

Run on Node.js 20+:

```sh
node --test tests/deny-by-default.test.mjs
node --test tests/security.test.mjs
```

Tests cover explicit deny precedence, default abstention, identity/capability binding, expiry, issuer/audience, revocation, exact scope, verifier failures/timeouts, evidence-append failure, event contract identifiers and monotonic stream counters.

## Limitations / release gates

- The repository adapter functions are injection points; this patch does not claim to supply production OS identity, cryptographic issuer key custody, durable distributed revocation, or host firewall enforcement.
- The in-process sequence/logical clock is not a multi-process ledger authority. The canonical ledger adapter must assign/validate stream ordering and reject duplicates.
- A successful policy decision is not sufficient to release an OS/browser/device capability unless the host boundary independently enforces it.
- Production acceptance still requires host-level outbound-deny controls, browser/CSP/service-worker review, independent network observation, and a verified durable ledger integration.
