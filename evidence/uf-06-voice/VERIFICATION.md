# UF-06 Voice — Verification Handoff

Repository: `HeavenzFire/EntangledMultimodalSystem-3`
Branch: `hardening/uf-06-voice-privacy`
Base: `feat/sophia-voice-presence` (`2444de89f617248b122abd4a266ed5f912d7b04d`)

## Changes in this branch

- Enforce `local: true` and loopback-only declared endpoints at the `VoiceController` dependency-injection boundary.
- Preserve local trust metadata on `LocalSpeechInput` and `LocalSpeechOutput`, so the documented wrapper integration remains valid.
- Schedule adapter `stop()` calls through promise continuations so synchronous adapter exceptions do not interrupt microphone resource teardown.
- Add regression coverage for wrapper metadata, remote adapter injection, and synchronous adapter-stop failures.
- Clarify that `local: true` is a trust declaration, not a sandbox or proof of zero network egress; the host must independently deny outbound network access.

## Evidence

- GitHub compare confirms this branch is 7 commits ahead of `feat/sophia-voice-presence`, 0 behind, with changes limited to `src/voice/README.md`, `src/voice/__tests__/voice.test.js`, `src/voice/local-adapters.js`, and `src/voice/voice-controller.js`.
- Focused Jest command documented by the module: `npx jest src/voice/__tests__ --runInBand`.
- Regression tests are authored, but execution is **NOT VERIFIED** in this handoff. The connected Windows device did not return terminal execution results, and no GitHub Actions run was associated with the branch commits.
- Real browser microphone permission, hardware capture, acoustic quality, local STT/TTS engines, avatar/room wiring, and outbound-network denial are **NOT VERIFIED**.

## Ledger handoff

A repository/org code search did not locate a published `heavenzfire.event.v1` schema or ledger endpoint. No event was posted and no schema is invented here. This document is a branch-local evidence handoff, not a claim of shared-ledger synchronization.

## Acceptance status

- Source-level adapter-boundary correction: implemented and GitHub-verified.
- Regression test additions: committed; execution pending.
- Browser/hardware integration: pending.
- End-to-end zero-egress audit: pending host-level network policy and measurement.
- Shared event-ledger publication: pending authoritative schema/endpoint.
