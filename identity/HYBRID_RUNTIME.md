# UF-01 Hybrid Identity Runtime Contract

This contract makes the deployment topology explicit: one stable identity operates across local/offline and online transports at the same time. It is not a local-only design and does not create a second identity for remote peers.

## Runtime invariants

- Local identity validation and permitted local work continue without network access.
- Online connectivity may coexist with local operation; every remote peer is authenticated and authorized per session.
- Remote egress requires an explicit, scoped, revocable runtime grant. A manifest declaration is never a grant.
- On network loss, local identity remains valid locally and locally produced events may be queued. Queued events are not marked verified merely because they were stored.
- Replay must be idempotent and revalidated against current authorization and revocation state. A revoked identity or expired grant cannot regain authority through replay.
- The local and online paths share the same identity ID, policy, event contract, and evidence references.

## Shared event ledger

Identity lifecycle events use `heavenzfire.event.v1`. The ledger is an append-only evidence sink with its own authenticated writer. UF-01 cannot self-authorize ledger writes. Events identify UF-01 as the component producer only after the composition root binds the authenticated runtime principal to that component ID.

The shared event schema and sequence/clock rules remain authoritative; this component does not redefine them. Event payloads must not contain credentials, private keys, personal records, or media.

## Security boundary

Default authorization is deny. Telemetry remains disabled; advertising and data extraction are prohibited. Identity manifests are descriptive declarations, not credentials, proofs, or capability grants. Production trust requires RFC 8785 canonicalization, digest verification, detached-signature verification, and an out-of-band trust root.

## Validation

Run both suites from the repository root:

```sh
node --test identity/manifest.test.js identity/hybrid-runtime.test.js
```

These tests validate the static contract. They do not prove that the live composition root, event writer, peer transport, signature verifier, or offline replay implementation is wired correctly; those require integration tests against the runtime and shared event bus.
