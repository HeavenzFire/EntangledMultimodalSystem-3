# UF-25 Continuity Thread

Repository: `HeavenzFire/EntangledMultimodalSystem-3`

## Scope

A local-first continuity primitive for the Unified Field and a future SISTER APP
integration with Muse. This change provides an auditable event spine and
checkpoint integrity; it does **not** claim a completed Muse connector,
multi-provider model router, or production deployment.

## Contract

- Shared event schema: `heavenzfire.event.v1`.
- Append-only JSONL records with SHA-256 hash chaining.
- Checkpoints include a canonical state digest and can be verified on restore.
- Unknown event types, malformed records, duplicate IDs, broken chains, and
  tampering fail closed.
- No network code, telemetry, advertisements, or automatic data export.
- External/consequential actions require explicit human approval. Model
  agreement is not approval.
- Store references and minimal metadata rather than children's/families'
  personal or case-identifying data. Encrypt storage at rest at the deployment
  layer and enforce OS-level access controls.

## Model-seat and Muse integration boundary

Treat every AI provider as an untrusted, replaceable seat behind a policy
adapter. A seat may propose or summarize; it cannot grant permissions, alter
ledger history, or execute consequential actions. Online adapters must be
opt-in, disclose the destination and data scope, and remain disabled offline.
Muse integration should use a versioned local IPC/API contract and explicit
consent; no assumed access to Muse internals.

## Run tests

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

## Limitations / release gates

The JSONL writer lock is process-local; deploy one writer per ledger or add a
cross-process lock before multi-process use. Hash chaining detects accidental
or unauthorized edits but is not a digital signature and cannot prevent an
attacker with write access from rewriting the entire file. Production requires
signed checkpoints, key management, encrypted backups, retention policy,
crash-recovery testing, and a verified Muse contract. The tests must run in CI
before this is considered verified.
