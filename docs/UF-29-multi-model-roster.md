# UF-29 — Multi-Model Roster

Repository: `HeavenzFire/EntangledMultimodalSystem-3`

## Scope

UF-29 adds a provider-neutral registry and deterministic routing layer for local,
offline, and online model seats. It is deliberately an orchestration primitive,
not an autonomous guardian and not a safety certification.

## Policy defaults

- New seats are unverified and cannot be selected until explicitly registered with
  `trust_state="verified"`.
- Remote execution is opt-in per request.
- `restricted` and `child_sensitive` requests can only select local/offline seats
  with `privacy_tier="local_only"`.
- Internal requests cannot route to online seats with the `standard` privacy tier.
- Quarantined and disabled seats are never eligible.
- No eligible seat means denial; there is no silent fallback.
- Model output is untrusted input. A separate guardian/policy layer must validate
  output before any consequential action.
- Provider adapters are injected by the host. This module stores no credentials
  and makes no network calls.

## API

- `ModelSeat`: declarative provider/model/capability/locality/trust metadata.
- `RoutingRequest`: capability, modality, locality, classification, and remote
  opt-in requirements.
- `MultiModelRoster.register()`, `select()`, `invoke()`, `quarantine()`,
  and `set_enabled()`.
- `EventLedger`: append-only in-memory hash chain using
  `heavenzfire.event.v1`. It records metadata only; do not pass prompts,
  completions, credentials, or personal data in event details.

## Evidence and limitations

The accompanying unit tests cover deterministic selection, default-deny trust,
remote opt-in, child-sensitive locality restrictions, quarantine, duplicate and
invalid IDs, capability matching, adapter failures, prompt redaction, and
ledger tamper detection.

The ledger is process-local and in-memory. It is not durable storage, a
distributed consensus log, or cryptographic proof of provider behavior. The
host must persist signed events and protect keys/storage separately. This
implementation does not yet integrate concrete provider SDKs or a Muse UI.
