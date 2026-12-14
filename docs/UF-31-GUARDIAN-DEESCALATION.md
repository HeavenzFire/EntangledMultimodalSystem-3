# UF-31 — Guardian De-escalation

Repository: `HeavenzFire/EntangledMultimodalSystem-3`

## Scope

A deterministic, dependency-free policy primitive for the Unified Field and
Muse sister application. It provides conservative conversational guidance,
explicit human handoff states, and a minimal hash-linked event envelope.

It is **not** a violence-prediction model, clinical tool, emergency dispatch
service, child-protection investigation system, or autonomous authority.

## Safety model

- The caller supplies explicit observations; this module does not infer intent
  or classify people from their words, identity, protected traits, or history.
- Immediate danger or a reported weapon stops automated mediation and routes
  to human/emergency assistance. The assistant must never advise approaching,
  disarming, threatening, or confronting a person.
- A child/dependent safeguarding flag requires appropriate human support.
  Children must never be tasked with mediation or investigation.
- Heated-but-not-dangerous interactions receive voluntary pause, reflective
  listening, and non-coercive next-step suggestions.
- A person may disengage. No forced reconciliation, persuasion loop, shame,
  retaliation, or engagement optimization.
- Human review is mandatory for urgent or safeguarding states. AI output is
  advisory and must not trigger punitive, legal, financial, employment, or
  custody decisions.

## Privacy and sovereignty

- No network calls, telemetry, model calls, persistent storage, or external
  dispatch occur in this package.
- Do not pass raw transcripts, names, phone numbers, precise locations, or
  child identifiers into the ledger.
- Event metadata is caller-controlled and must be minimized. The hash chain
  detects alteration; it does not encrypt data, prove who authored it, or
  provide tamper-proof storage.
- Local/offline operation is supported by design. Online model adapters, if
  later connected, require explicit data minimization, endpoint allowlisting,
  and informed authorization.

## Shared event contract

Each ledger record uses `heavenzfire.event.v1` and includes a UTC timestamp,
event type, actor role, action, minimal metadata, previous hash, and event hash.
The caller owns persistence, access control, retention, export, and deletion.
No personal or conversational content is stored by this module.

## Usage

```python
from guardian_deescalation import DeescalationInput, assess_situation

assessment = assess_situation(DeescalationInput(level="heated"))
print(assessment.decision.status)
print(assessment.decision.suggested_language)
```

Run tests from the repository root:

```bash
python -m unittest tests.test_guardian_deescalation -v
```

## Required before production

1. Independent safeguarding review and jurisdiction-specific emergency routing.
2. Human-factors testing with diverse participants and trauma-informed reviewers.
3. Threat model for coercive use, prompt injection, data leakage, and insider abuse.
4. Red-team evaluation of false reassurance, missed danger, and unsafe escalation.
5. Accessibility and localization review; never assume a single language or
   emergency number is universal.
6. Operational runbook, named human escalation owners, and tested fallback when
   no human responder is available.
7. External persistence adapter with access controls, retention limits, and
   independently verified audit integrity.
8. Model adapter integration only after consent, redaction, and offline fallback
   tests pass.

## Evidence boundary

The unit tests exercise deterministic branch behavior and event-chain integrity.
They do not establish real-world effectiveness, accuracy of user-supplied
observations, clinical safety, reduced violence, child-protection outcomes, or
production readiness.
