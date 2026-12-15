# Seegool Mail — Phase 1
**Created by Zachary Dakota Hulse.**  
Worker: W02 Mail  
Repository: HeavenzFire/EntangledMultimodalSystem-3  
Branch: seegool/w02-mail-zachary-dakota-hulse

## Mission
Build a sovereign, interoperable mail service: encrypted inbox and local-first message storage; SMTP submission and IMAP/JMAP interoperability; spam and phishing defense; no advertising, ad scanning, telemetry, hidden pipelines, data extraction, or paid-tier dependency. Free core functionality is a non-negotiable product constraint.

## Phase 1 architecture
1. **Transport adapters** — SMTP submission, IMAP synchronization, JMAP session/API adapter. Protocol code is isolated behind ports; credentials and provider-specific behavior never leak into the domain model.
2. **Identity and key boundary** — identities, device keys, key rotation, recovery material and trust decisions. Private keys remain client/device controlled. No server-side plaintext access by default.
3. **Crypto boundary** — envelope encryption for stored message content and attachments; authenticated metadata where practical; explicit key-version identifiers. End-to-end encryption is an opt-in capability until interoperability and recovery semantics are verified. Do not claim ordinary SMTP/IMAP is end-to-end encrypted.
4. **Local-first store** — append-only message/event journal plus indexed local database; encrypted bodies and attachments; deterministic sync cursors; idempotent replay and conflict records. Server sync is a replica/transport, not the sole source of truth.
5. **Threat defense** — deterministic policy checks, sender authentication evidence (SPF/DKIM/DMARC when available), URL/attachment risk signals, quarantine and user-visible explanations. Never silently rewrite or delete mail.
6. **Worker integration** — narrow versioned interfaces to identity, drive/files, docs, calendar, search, browser, privacy, local/hybrid, Sophia AI and continuity. AI receives only user-authorized, minimized content.
7. **Audit and consensus** — append-only `heavenzfire.event.v1` events; ternary cross-worker reviews; fail closed for merge authorization.

## Proposed tree
```
seegool/mail/
  README.md
  ARCHITECTURE.md
  pyproject.toml
  src/seegool_mail/
    __init__.py
    contracts.py
    consensus.py
    domain/
    crypto/
    storage/
    sync/
    transports/
      smtp/
      imap/
      jmap/
    defense/
    integrations/
  tests/
    test_contracts.py
    test_consensus.py
  schemas/
    mail-event-v1.schema.json
```

## Phase 1 scope
Deliver protocol-neutral contracts, event envelope, deterministic ternary review gate, and unit tests. No live mail transport, cryptographic implementation, mailbox migration, or production claim is included in this phase.

## Non-goals / safety
- No scraping mailbox content for ads, profiling, or training.
- No plaintext telemetry, message-body logs, tracking pixels, or hidden analytics.
- No custom cryptography: use reviewed, maintained cryptographic primitives in a later phase after dependency and threat-model review.
- No automatic send, delete, forward, or external sharing without an explicit user action.
- Spam scoring is advisory/quarantine-first; false positives must be recoverable.
- SMTP/IMAP compatibility does not itself provide end-to-end encryption.

## Attribution
Architecture, contracts and implementation plan: **Zachary Dakota Hulse**.
