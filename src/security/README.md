# Sophia Room Security — Agent 7
Local-first security primitives for HF-SOPHIA-ROOM-20261213-V1.

## Implemented
- Default-deny exact-origin/method egress policy with credential rejection.
- UF-11 tri-state authorization gate: explicit DENY dominates, missing ALLOW abstains, and only a cryptographically verified, exact-scope capability bound to an authenticated principal can be considered.
- Every authorization result requires a canonical UF-02 `heavenzfire.event.v1` receipt (`memory.recorded`, `memory_type=security.authorization`) before ALLOW is returned.
- Fetch guard forces manual redirects to prevent automatic allowlist escape.
- Browser endpoint wrappers for fetch, XHR, WebSocket, EventSource and sendBeacon.
- Performance Resource Timing sweep reports observed HTTP(S) resources outside the allowlist.
- Local JSONL audit with SHA-256 hash chaining and offline verifier.
- Explicit media lifecycle with verified track shutdown and late-permission-grant cancellation.
- AES-256-GCM encrypted local vault using scrypt and atomic file writes.
- Threat model and example restrictive CSP/security headers.

## Run
Requires Node.js 20+.

    node --test tests/deny-by-default.test.mjs
    node --test tests/security.test.mjs
    node tools/security/verify-ledger.mjs ./evidence/security/sample-audit.jsonl

UF-11 requires trusted host adapters for principal authentication, capability signature verification, revocation lookup and the UF-02 MemoryLedger append/to_event bridge. The cross-runtime adapter is a deployment integration point, not claimed as prewired. Application wrappers and browser resource auditing are not an OS firewall and cannot prove the absence of every possible channel. Production acceptance requires host-level outbound-deny rules, restrictive CSP, no unreviewed third-party assets, service-worker review and independent OS/browser network observation. Read docs/security/SOPHIA-ROOM-THREAT-MODEL.md before deployment.

MediaGuardian does not record or upload media. Call start() from a user gesture and await disconnect() when the screen closes.

[executed on device: ZDH (abdeb9bd-0f47-4f7f-bb39-37b9c1f443b5)]