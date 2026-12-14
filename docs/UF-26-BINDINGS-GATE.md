# UF-26 — Bindings Gate

Repository: `HeavenzFire/EntangledMultimodalSystem-3`

## Purpose

UF-26 adds a deterministic, fail-closed authorization boundary between the
Frankenstein model ensemble and any future tool/binding adapter. A model output,
reviewer agreement, model identity, or prompt text never grants a capability.
The gate does not execute tools; callers must invoke it before every binding
use and must separately enforce authorization at the tool boundary.

## Ternary decision contract

| Value | Decision | Meaning |
|---:|---|---|
| -1 | DENY | Unknown binding, unapproved capability, malformed identity/value, or audit failure |
| 0 | ABSTAIN | Required provenance is absent; caller must not proceed |
| +1 | ALLOW | Exact configured binding/capability match and required provenance present |

Only explicit `BindingRule` entries can allow a binding. Rules requiring provenance
must enumerate trusted provenance source identifiers; missing provenance abstains,
and a source outside that allowlist is denied. There is no wildcard, model-vote
override, implicit fallback, or automatic privilege inheritance.

## Local/offline operation and data handling

- Core implementation uses only the Python standard library.
- The ledger is a local JSONL file; no network calls or telemetry are performed.
- Raw binding values are never written to the ledger. Only a SHA-256 digest is recorded.
- Create the ledger inside a user-controlled directory with restrictive filesystem
  permissions and a retention/backup policy appropriate to the deployment.
- HTTPS is still required for remote model endpoints; this gate does not change
  endpoint transport policy.
- Use one ledger writer per path. Multi-process deployments must provide an
  external serialization mechanism before sharing a ledger file.

## Shared event contract

Every decision event uses `heavenzfire.event.v1` and includes:
`event_id`, UTC `occurred_at`, `event_type`, `binding`, `capability`,
pseudonymous `principal`, integer `decision`, `reason`,
`provenance_present`, `value_sha256`, `previous_hash`, and `event_hash`.
The hash chain detects accidental or unauthorized edits; it is not a digital
signature and does not prove who wrote an event. Protect the file and its host.

## Integration rule

Call `BindingGate.evaluate(BindingRequest(...))` immediately before resolving
or invoking a model/tool binding. Continue only when `result.allowed is True`.
Treat DENY and ABSTAIN identically as non-executable at the call site. Never
pass untrusted model-generated binding names into an unrestricted resolver.

## Verification

Run:

```bash
python -m unittest tests.test_bindings_gate tests.test_frankenstein_core -v
```

Tests cover explicit allow, unknown-binding denial, capability-escalation
denial, missing-provenance abstention, untrusted-provenance denial, malformed identity denial, non-JSON
value denial, value redaction, hash chaining, and tamper-triggered fail-closed
behavior.

## Mini-worker review record

- Builder: allowlist-based binding/capability contract; no dynamic evaluation.
- Tester: adversarial unit tests cover deny, abstain, allow, audit chaining,
  tampering, and secret-value non-persistence.
- Adversary: checked unknown names, privilege escalation, blank principal,
  missing provenance, non-JSON values, and modified ledger records.
- Documenter: integration contract, offline behavior, ledger limitations, and
  verification command recorded here.

These are role-based review passes, not claims that independent autonomous
agents or production deployments executed the tests.
