# UF-32 — Sovereign Workspace Shell

## Status
Initial, additive implementation. This is a security-oriented foundation, not a claim that every model provider, Muse integration, offline installer, or production deployment is complete.

## Architecture
- **Runtime:** `WorkspaceRuntime` owns immutable workspace configuration, a model-seat registry, and a fail-closed policy engine.
- **Model seats:** `ModelRoster` registers provider/model identities and capabilities. It selects eligible seats but does not execute providers or transmit prompts.
- **Policy:** decisions are ternary: `-1 DENY`, `0 ABSTAIN`, `+1 ALLOW`. Unknown actions abstain. Remote seats require online mode and explicit consent. High-impact actions never receive automatic authorization.
- **Shell:** `WorkspaceShell` exposes a small allowlist (help, status, models, ledger verify, exit). It deliberately does not pass user input to an operating-system shell.
- **Ledger:** `EventLedger` writes `heavenzfire.event.v1` JSONL records with a SHA-256 hash chain, sequence numbers, and a restricted metadata allowlist. Prompt, message, email, phone, address, credentials, and unapproved detail keys are omitted.

## Sovereignty defaults
Offline mode is the default. Telemetry, advertisements, and data extraction are hard-disabled by configuration validation. No network client, analytics SDK, provider adapter, or background process is instantiated by this package.

## Run tests
```bash
python -m unittest discover -s tests -p 'test_sovereign_workspace.py' -v
```

## Known boundaries / next integration gates
1. Add provider adapters only behind per-provider consent, scoped credentials, timeouts, and explicit data egress review.
2. Add encrypted-at-rest storage and key lifecycle management before storing sensitive case or family information.
3. Add a signed ledger checkpoint or external append-only anchor; a local hash chain detects edits but cannot prevent a privileged actor from rewriting the entire file.
4. Add a sandboxed plugin API; the current shell intentionally does not execute arbitrary commands.
5. Add Muse IPC only after defining an authenticated local protocol, origin checks, and a threat model.
6. Human review is mandatory for financial transfers, emergency interventions, law-enforcement referrals, and other high-impact actions.

## Event schema
Each event contains `schema`, `sequence`, `occurred_at`, `event_type`, `actor`, `outcome`, `details`, `previous_hash`, and `hash`. Keep event details metadata-only; do not put case narratives, personal identifiers, prompts, or raw user content in the ledger.
