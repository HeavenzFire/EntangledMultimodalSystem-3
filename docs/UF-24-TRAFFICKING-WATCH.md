# UF-24 Trafficking Watch — safety contract and operating notes

## Mission and scope

UF-24 is a privacy-preserving safeguarding workflow for trained human responders.
It captures a small, structured signal and an opaque evidence reference, routes it
to a qualified human reviewer, and records whether a human initiated an external
referral. It does **not** identify victims or perpetrators, detect trafficking,
investigate people, or contact authorities automatically.

## Non-negotiable safety controls

- No public search, face recognition, scraping, geolocation, device tracking,
  social-graph inference, suspect scoring, or automated accusation.
- No names, dates of birth, phone numbers, addresses, precise locations, free-text
  narratives, photographs, chat logs, or raw documents in this module or ledger.
- Evidence is held only by an authorized professional in an approved, separate
  evidence-management system. This module stores opaque `evr_` references only.
- Access is deny-by-default. The workflow requires an injected trusted authorization
  adapter; role strings alone are never authentication. Intake requires a trained
  intake worker; review and referral recording require a safeguarding supervisor;
  auditors are read-only. With no adapter configured, every action is denied.
- A referral is recorded only after a supervisor accepts the signal for human
  follow-up. The system never makes the referral itself.
- Immediate danger is not handled by software: staff must use local emergency
  procedures and contact emergency services / child-protection professionals.
- Never confront a suspected trafficker, alert a suspected exploiter, or publish
  information that could reveal a child's identity or location.

## Workflow

1. A trained worker records a permitted signal category, urgency, source category,
   and (optionally) opaque evidence references.
2. A safeguarding supervisor reviews it and records one of the constrained
   decisions. No model or score makes this decision.
3. If accepted for follow-up, a supervisor independently initiates the referral
   through the organization's approved channel and records only the route category.
4. An auditor can inspect status and the event ledger without changing a case.

## Shared event ledger

Events use schema `heavenzfire.event.v1` and event types:
- `uf24.signal_received`
- `uf24.human_reviewed`
- `uf24.referral_recorded`

The local JSONL adapter writes with owner-only permissions, fsyncs each append,
and links records with SHA-256 hashes. Hash chaining is tamper-evident, not a
digital signature and not proof of who authored an event. Production deployments
must supply an independently authenticated authorization adapter, key management,
encrypted backups,
retention/deletion policy, access monitoring, and independent restore testing.
Do not place survivor-identifying material in this ledger.

## Mini-worker responsibilities

- Builder: implement the narrow intake, review, referral-recording, and ledger API.
- Tester: exercise authorization, schema allowlists, state transitions, and integrity.
- Adversary: attempt role bypass, PII injection, evidence URL/path injection, and
  ledger tampering; reject any design that enables public accusation or tracking.
- Documenter: maintain this safety contract, escalation boundaries, and evidence log.

These are review responsibilities, not claims that independent agents or workers
were actually run in this change.

## Deployment status and known limitations

This branch is a hardened reference implementation, not a production-ready service.
Case state currently lives in process memory and is lost on restart; only event metadata
is persisted by the optional local JSONL ledger. A production deployment must provide
transactional case persistence/replay, authenticated authorization, encryption and key
management, retention/deletion controls, backup/restore tests, monitoring, and approved
professional escalation procedures. No live trafficking detection or external referral
integration is implemented or claimed.

## Verification

Run:

```bash
python -m unittest tests.test_uf24_trafficking_watch -v
```

The tests are deterministic unit tests using an in-memory event sink and temporary
local ledger. They do not establish legal compliance, operational readiness,
detection accuracy, or suitability for real survivor data. Before real-world use,
obtain review from child-safeguarding specialists, survivor-informed practitioners,
privacy counsel, and the relevant local authorities.
