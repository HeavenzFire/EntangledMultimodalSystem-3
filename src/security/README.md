# Sophia Room Security — Agent 7
Local-first security primitives for HF-SOPHIA-ROOM-20261213-V1.

## Implemented
- Default-deny exact-origin/method egress policy with credential rejection.
- Fetch guard forces manual redirects to prevent automatic allowlist escape.
- Browser endpoint wrappers for fetch, XHR, WebSocket, EventSource and sendBeacon.
- Performance Resource Timing sweep reports observed HTTP(S) resources outside the allowlist.
- Local JSONL audit with SHA-256 hash chaining and offline verifier.
- Explicit media lifecycle with verified track shutdown and late-permission-grant cancellation.
- AES-256-GCM encrypted local vault using scrypt and atomic file writes.
- Threat model and example restrictive CSP/security headers.

## Run
Requires Node.js 20+.

    node --test tests/security.test.mjs
    node tools/security/verify-ledger.mjs ./evidence/security/sample-audit.jsonl

Application wrappers and browser resource auditing are not an OS firewall and cannot prove the absence of every possible channel. Production acceptance requires host-level outbound-deny rules, restrictive CSP, no unreviewed third-party assets, service-worker review and independent OS/browser network observation. Read docs/security/SOPHIA-ROOM-THREAT-MODEL.md before deployment.

MediaGuardian does not record or upload media. Call start() from a user gesture and await disconnect() when the screen closes.

[executed on device: ZDH (abdeb9bd-0f47-4f7f-bb39-37b9c1f443b5)]