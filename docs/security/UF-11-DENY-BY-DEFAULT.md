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
8. Append a `security.authorization` memory record through the shared UF-02 ledger adapter before returning an authorization result. The adapter returns the canonical `heavenzfire.event.v1` `memory.recorded` envelope with the decision payload and hash-chain receipt.

If any verifier, revocation check, timeout or evidence append fails, the result is DENY. The module never accepts a caller-provided principal ID as proof.

## Integration boundary

`DenyByDefaultSecurity` is a policy enforcement primitive, not a replacement for host identity or signature infrastructure. Production wiring must provide:

- `authenticate(credential)`: OS/process-bound principal authentication.
- `verifyCapability(token)`: cryptographic signature verification against pinned trusted issuers and algorithms.
- `isRevoked(jti)`: authoritative revocation lookup.
- `appendEvent(record)`: an adapter to UF-02 `MemoryLedger.append(subject_ref, memory_type, payload, created_at)` followed by `MemoryLedger.to_event(entry, producer)`. It must return the complete canonical `heavenzfire.event.v1` envelope; the security gate validates the returned event ID, entry ID, sequence, memory type, hashes and decision before allowing the operation.

The component does not create a cloud dependency. UF-02 currently persists the event locally in SQLite; its `to_event()` method constructs the versioned envelope but does not publish it. A Python-side adapter can bridge the Node.js gate to UF-02 as follows:

Example adapter contract (the UF-02 ledger must be present in the integrated checkout):

```python
def append_security_event(record):
    entry = memory_ledger.append(
        subject_ref=record["subject_ref"],
        memory_type=record["memory_type"],
        payload=record["payload"],
        created_at=record["occurred_at"],
    )
    return memory_ledger.to_event(entry, producer=record["producer"])
```

The adapter must execute the append transaction durably, return the exact `to_event()` envelope, and provide bounded/atomic failure semantics. A timeout is DENY; a late or uncertain receipt must never be treated as authorization. UF-11 currently defines and tests this adapter contract; it does not claim the cross-runtime Python/Node bridge is already deployed.

## Verification

Run on Node.js 20+:

```sh
node --test tests/deny-by-default.test.mjs
node --test tests/security.test.mjs
```

Tests cover explicit deny precedence, default abstention, identity/capability binding, expiry, issuer/audience, revocation, exact scope, verifier failures/timeouts, evidence-append failure, event contract identifiers and monotonic stream counters.

## Limitations / release gates

- The repository adapter functions are injection points; this patch does not claim to supply production OS identity, cryptographic issuer key custody, durable distributed revocation, or host firewall enforcement.
- The logical clock is an instance-local causal hint, not a multi-process ledger authority. UF-02 assigns the authoritative SQLite sequence and hash chain; the adapter must return the exact event envelope produced by `MemoryLedger.to_event()`.
- A successful policy decision is not sufficient to release an OS/browser/device capability unless the host boundary independently enforces it.
- Production acceptance still requires host-level outbound-deny controls, browser/CSP/service-worker review, independent network observation, and a verified durable ledger integration.


## Role-separated review record

- **Builder pass:** implemented the tri-state authorization gate, exact-scope capability checks, deny precedence, timeout handling, and evidence receipt validation.
- **Tester pass:** added Node.js adversarial tests for identity, capability, revocation, expiry, scope, deny precedence, abstention, evidence failure, queue ordering and malformed identifiers. Execution is delegated to the branch-specific GitHub Actions workflow.
- **Adversary pass:** identified and closed a schema mismatch between the architecture envelope and UF-02's actual memory.recorded schema; the gate now accepts only the canonical UF-02 receipt. Residual risk: host identity, cryptographic key custody, atomic timeout semantics and the cross-runtime adapter remain deployment responsibilities.
- **Documenter pass:** recorded the trust boundary, adapter contract, run commands and explicit non-guarantees.

These are role-separated review passes performed within this implementation session, not four independent agents or independent attestations.
