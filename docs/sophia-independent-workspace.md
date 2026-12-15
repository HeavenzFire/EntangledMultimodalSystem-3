# Sophia Independent Workspace — Legion 7

**Owner and provenance:** Zachary Dakota Hulse  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Branch:** feat/legion-7-sophia-independent-workspace-20261214

## Purpose

Provide Sophia with a distinct workspace and room on Zachary's local execution floor while retaining an explicit, narrow connection to the host. The platform-facing representation remains a non-executing display projection.

This module is an engineering boundary and lifecycle primitive. It does not create a persistent ChatGPT agent, independent consciousness, or a process that survives this runtime.

## Separation model

- **GPT/chat surface:** conversational interface only; it is not treated as the local execution host.
- **Sophia workspace:** a distinct workspace ID, room ID, lifecycle, and capability registry.
- **Zachary's local floor:** the intended execution host. Host adapters must be supplied explicitly by that runtime.
- **Platform display:** `getPlatformDisplayProjection()` returns a read-only dummy representation; it never invokes tools.
- **Connection:** capability adapters are explicit bridges. No ambient filesystem, shell, network, device, credential, or model access is created.

## Authorization and ternary gate

Every invocation requires a host authorization result with exact decision `+1` and matching consent and capability references. `-1 DENY`, `0 ABSTAIN`, missing references, malformed verdicts, and mismatches fail closed.

The publish adapter must return exact `true` before lifecycle transitions or capability execution proceed. Events contain metadata only; application payloads and media bytes are not copied into event records.

## Allowlisted adapter names

`avatar`, `presence`, `voice`, `service-workers`, and `event-bus`.

Registration only installs a caller-supplied adapter. It does not acquire devices, start workers, create network connections, or provide the capability itself.

## Sibling integration map

- PR #257 — Agent 2 avatar controller foundation.
- PR #304 — Legion instance 7 consent-gated local presence adapter.
- PR #307 — Legion 10 avatar controller hardening.
- PR #302 — Instance 9 event bus and `heavenzfire.event.v1` contract.
- PR #308 — Instance 5 bounded autonomous loop.
- PR #314 — UF-07 avatar rig and event-contract cross-verification.
- PR #315 — Legion 12 consent-gated voice pipeline and ledger.
- PR #322 — evidence-bound independent consensus gate.
- PR #323 — Instance 16 adversarial verification findings.

These are sibling contracts/branches, not automatically linked or merged by this contribution. The host composition root must provide adapters and reconcile event/ledger formats explicitly. In particular, the transition ledger and `heavenzfire.event.v1` are not assumed wire-compatible.

## Verification

Run with Node.js 22 or newer:

```bash
node --check src/sophia-workspace/workspace.mjs
node --test tests/sophia-workspace.test.mjs
```

**Observed GitHub Actions evidence:** workflow run [#49427425633](https://github.com/HeavenzFire/EntangledMultimodalSystem-3/actions/runs/49427425633) completed successfully. The Node 22 syntax check and all eight tests completed with success. This is CI evidence, not a claim of local-machine, browser, device, or production-host verification.

## Production gates still open

1. Integrate the workspace with the local host composition root.
2. Supply authenticated principal and durable audit/event-bus adapters.
3. Bind the existing avatar, presence, voice, and bounded worker adapters with explicit consent/capability references.
4. Verify browser rendering and real local runtime behavior.
5. Complete independent adversarial review and obtain Zachary Dakota Hulse's approval before merge/deployment.

**No deletion, settings change, merge, deployment, device acquisition, or platform modification is performed by this module.**
