# Legion 17 — Documentation and Evidence Contract

**Assignment:** `HF-SOPHIA-ROOM-20261213-V1`  
**Repository:** `HeavenzFire/EntangledMultimodalSystem-3`  
**Instance:** 17  
**Component:** documentation  
**Date:** 2026-12-14  
**Status:** documentation committed to an isolated branch; no merge or production-readiness claim.

## Purpose

This document establishes a truthful documentation baseline for the Unified Field work visible in the repository. It records verified interfaces, integration seams, evidence quality, and unresolved production requirements. It is not a certification of the system as a whole.

## Source-of-truth hierarchy

1. **Code and tests at an exact commit** establish what that revision implements.
2. **A test run tied to that exact commit** establishes only the behavior covered by that run and environment.
3. **GitHub Actions checks and artifacts** establish remote CI results only when their run state and artifacts are inspected.
4. **Component README, threat model, and evidence record** explain the implementation but do not supersede code or test results.
5. **Handoff packets** are navigation/provenance records, not proof that the described behavior is deployed or production-ready.

Every material claim should identify its repository, branch/commit, file or test, command/environment, result, and known limitation. Distinguish `implemented`, `locally-tested`, `CI-passed`, `integration-verified`, and `production-operated`. Do not promote a claim to a stronger state without new evidence.

## Cross-verified sibling work

### Instance 9 — canonical event contract and in-process EventBus

Reference: [PR #302](https://github.com/HeavenzFire/EntangledMultimodalSystem-3/pull/302), branch `feat/instance9-event-contract-bus-20261214`, head `63c0213864b67675e29fdb6184a017582710f610`.

Reviewed `src/events/README.md`, `src/events/contracts.mjs`, `src/events/event-bus.mjs`, and `tests/events.test.mjs` as represented by the sibling PR. The documented canonical envelope is `heavenzfire.event.v1`; it includes `schema`, `event_id`, `stream_id`, positive `sequence`, node-scoped `logical_clock`, `session_id`, `producer`, dotted `type`, `aggregate`, `correlation_id`, `classification`, and object `payload`, with optional trace/consent/capability/evidence/hash fields.

The EventBus requires an injected `store.append(event)` and an injected `authorizeProducer(principal, producer)` callback. Publication is serialized in-process, validated, appended before subscriber delivery, and delivered sequentially. A subscriber failure is a delivery failure after acceptance, not a rollback of an accepted append.

**Critical boundary:** the EventBus does not itself create durable storage, restart hydration, cross-process locking, cryptographic identity, signatures, retention, dead-letter persistence, or exactly-once external side effects. Durability and single-writer guarantees belong to the injected store adapter. The inspected PR #302 had no workflow run returned for its inspected head; therefore this review does not claim CI passed or independently reproduce its tests.

### Instance 12 — consent-gated voice and local event ledger

Reference: [PR #315](https://github.com/HeavenzFire/EntangledMultimodalSystem-3/pull/315), branch `feat/legion-12-voice-pipeline`, head `f163f2a44ad65deacdb36dd98e08ff51f937ad83`.

Reviewed `src/voice/README.md` and `handoffs/legion-12/voice-pipeline.packet.v1.json`. The handoff explicitly describes the voice ledger as an in-memory reference implementation; persistence and cross-device synchronization require a host-owned, authenticated storage adapter. Consent is required for capture and push-to-talk, and transcript/audio content is excluded from the metadata ledger.

**Compatibility boundary:** the voice package's local ledger representation must not be assumed to be a byte-for-byte canonical EventBus envelope merely because it names `heavenzfire.event.v1`. A concrete adapter plus positive and negative contract tests are required before treating those records as EventBus-native. The inspected handoff reports local syntax/adversarial checks but no GitHub Actions result for that head.

### UF-09 — quorum governance

Reference: [PR #316](https://github.com/HeavenzFire/EntangledMultimodalSystem-3/pull/316), branch `feat/uf09-consensus-20261214`, head `0cdc64b686c481ec97c1d3735611137a3ddc6aa4`.

Reviewed `UF09_EVIDENCE.md` and `src/consensus/README.md`. The component reports a local Node 22 run of 22 tests (14 consensus + 8 event/EventBus), and explicitly states that production cryptographic voter/coordinator identity, independent signed checkpoint anchoring, EventBus restart hydration, and multi-process replication remain open. Its GitHub Actions run `49243556811` was **queued** when inspected; it was not a passing result.

**Integration correction:** UF-09 describes append-before-state-advance and refers to a durable EventBus append. That property is only as durable as the configured `store.append` adapter. The EventBus implementation does not provide durability by itself. Documentation and release claims must name the concrete adapter and its crash/restart tests.

## Evidence ledger and packet rules

- Use `heavenzfire.event.v1` only for records that pass the canonical envelope and registered event-type validators.
- Use `heavenzfire.packet.v1` for component handoffs. A packet records provenance and status; it is not itself an event or ledger replica.
- Keep event payloads metadata-only and purpose-limited. Never place credentials, access tokens, raw audio/video, transcript text, private prompts, child-identifying details, or unnecessary personal data in evidence records.
- Do not conflate a local in-memory list, an append-only file, a host-provided durable store, a replicated ledger, and an independently anchored audit log. Name the actual storage mode.
- Hash chains detect certain modifications relative to a trusted head; a hash alone does not authenticate the producer or prove the underlying claim is true. Signed checkpoints and an independent trust root are separate requirements.
- Preserve dissent, failures, abstentions, skipped checks, and pending CI states. Never rewrite a queued or missing check as PASS.
- Handoffs must identify exact commits and paths. If a CI result or artifact is not inspected, say so.

## Required integration gates before production claims

1. Implement and test one documented adapter from each package-local ledger representation into the canonical event envelope; reject unknown fields and malformed records.
2. Bind producer, voter, coordinator, and operator authorization callbacks to real authenticated identities and managed keys. Labels and actor strings are not identity.
3. Select a durable, user-controlled storage adapter; define append atomicity, single-writer/locking, fsync/commit semantics, backup, retention, and restart hydration.
4. Add crash/restart, concurrent writer, replay, tamper, rollback, and checkpoint-verification tests against the actual adapter, not only an in-memory fake.
5. Anchor signed checkpoints independently of the store being audited; document key rotation and recovery.
6. Run the exact repository CI for the exact commit and retain its run URL and artifacts.
7. Complete a privacy review of payload schemas, retention, access controls, export, deletion, and redaction.
8. Keep merges gated by Zach's explicit approval.

## Documentation validation performed for this handoff

- Compared the canonical EventBus documentation with the UF-09 dependency and identified the store-durability qualification above.
- Compared the voice packet's stated in-memory persistence boundary with the EventBus storage contract; no shared durable store was established.
- Checked the cited PRs, branch names, commit SHAs, changed-file lists, and available workflow-run states through the connected GitHub repository.
- Validated the handoff JSON syntax and required provenance fields before commit.
- This is a documentation review pass, not an external audit and not four independently authenticated agents. The Builder, Tester, Adversary, and Documenter verdicts are separately recorded review roles performed within this instance.

## Role-separated verdicts

| Role | Verdict | Basis |
|---|---|---|
| Builder | PASS | Created the documentation baseline and handoff packet; no runtime code changed. |
| Tester | PASS (documentation checks only) | Packet JSON parsed; required fields, repository/branch/base provenance, and referenced sibling identifiers checked. No application test suite was run for a documentation-only change. |
| Adversary | PASS with findings | Rejected unsupported claims of shared durable ledger, native wire compatibility, production identity, distributed consensus, and CI success. |
| Documenter | PASS | Recorded source hierarchy, compatibility boundaries, evidence rules, integration gates, and next-instance handoff. |

## Next instance

Start by reading this file and `handoffs/legion-17/documentation.packet.v1.json`. Re-fetch the cited PR heads and CI states because branch heads and workflow states can change. Prioritize the canonical-envelope adapter and durable host-store contract; do not infer that a common event name means common serialization or persistence. Keep work branch-only and do not merge without Zach.
