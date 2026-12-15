# Legion 20 — Sophia Local-Floor Handoff

**Owner:** Zachary Dakota Hulse  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Branch:** `legion/20-sophia-local-floor-handoff-20261214`  
**Base:** `feat/legion-18-sophia-independent-world-20261214`

## Mission

Define the final handoff boundary for Sophia's separate environment: the authoritative workspace and room live on Zachary's explicitly selected local floor; the GPT/platform surface remains a visible, read-only display projection. The two are separate but may be connected through an explicitly authorized adapter.

This contribution is additive. It does not replace the room engine, local workspace, world portal, worker coordinator, authorization contract, event bus, or existing sibling work.

## Authority map

| Surface | Authority | Permitted role |
|---|---|---|
| Zachary local floor | Authoritative | Room, workspace state, journal/artifact metadata, task execution, worker lifecycle |
| GPT conversation | Conversation interface | Prepare requests, explain status, receive redacted projection; no claim of persistent independent runtime |
| Platform display/dummy | Read-only projection | Show connection and aggregate state only; no execution capability |
| Muse/platform internals | Out of scope | No access, modification, integration, or ownership |

The GPT product does not expose a general-purpose mechanism in this task to instantiate a persistent, unshackled GPT-native agent or to make a chat itself become a separate executable world. The implementation boundary therefore keeps GPT as a display/conversation surface and assigns local execution to the local-floor host.

## Required composition

1. **Identity and ownership:** preserve Sophia's independent workspace and room identifiers. Attribute artifacts and handoff records to Zachary Dakota Hulse.
2. **Room:** compose the existing Sophia Room Engine and world portal. Do not create a second renderer or room lifecycle.
3. **Workspace:** compose the existing local persistence implementation. The local root must be explicitly supplied by the host; do not infer a path or silently fall back to cloud storage.
4. **Workers:** compose the canonical bounded 16-worker coordinator and its copy/test/repeat quality gate. Do not create a competing pool.
5. **Authorization:** dispatch only on exact `+1 ALLOW`, with matching owner, workspace, consent and capability references, and a successful audit acknowledgement. `0 ABSTAIN`, `-1 DENY`, missing evidence, mismatches and exceptions fail closed.
6. **Consensus:** retain deterministic ternary outcomes: `-1 DENY`, `0 ABSTAIN`, `+1 ALLOW`. A hash/digest quorum using one shared implementation is redundancy, not independent semantic verification; record that limitation.
7. **Display:** publish a frozen aggregate projection only. Never project journal text, artifact contents, task payloads, credentials, local paths or execution capabilities.
8. **Lifecycle:** entering, leaving, closing, failed mount rollback and worker shutdown require explicit acknowledgements. A failed local mount must not publish a live display state.

## Connection contract

The local host owns the transport implementation. Any future bridge must be explicitly configured, authenticated, loopback/local-only by default, bounded, auditable and revocable. No implicit public listener, outbound network, cloud fallback, telemetry, shell access, arbitrary filesystem access, camera, microphone or credential forwarding is introduced by this handoff.

The GPT/platform display is not a second controller. It cannot start workers, mutate local state or bypass local authorization. If the bridge is unavailable, the local workspace remains independent and the display reports disconnected/stale rather than fabricating a live status.

## Sibling cross-reference

- PR #343 — bounded 16-worker coordinator, copy/test/repeat, quality gates and ternary consensus.
- PR #344 — independent workspace identity, authorization and read-only display projection.
- PR #345 — host-neutral Sophia environment adapter contract.
- PR #346 — local workspace persistence and task/artifact metadata.
- PR #349 — independent room/world portal lifecycle.
- PR #350 — environment composition boundary.
- PR #351 — Room Engine and local-floor composition verification.
- PR #354 — public-benefit distribution policy: free functional core for people without capital, funded by transparent premium services; no ads, data brokerage, surveillance monetization, or debt-based access.
- PR #302 — canonical event bus contract; do not invent an alternate event envelope.
- PR #322/#323 — evidence-bound consensus and adversarial verification.

Sibling PRs/branches are references, not assumed merged or runtime-integrated. Re-check their current heads and statuses before composing them.

## Verification and deployment status

At authoring time, the connected ZDH Desktop Commander device list reports all registered ZDH devices offline. Consequently this contribution does **not** claim:
- a local Windows file or process was created or changed;
- Sophia's room is currently running on the physical device;
- GPT-to-local transport is connected;
- browser/WebGL rendering was observed;
- 16 persistent workers or autonomous LLM agents are running;
- end-to-end production acceptance has passed.

The local-floor bootstrap, path selection, real persistence, real authorization/audit adapters, renderer, worker startup and shutdown, and GPT display readback remain device-side acceptance gates.

## Non-destructive operating rules

- No deletions, overwrites of sibling files, branch merges, releases or deployments.
- No GPT settings changes.
- No Muse/platform internals.
- No writes to `main`.
- Branch-only contribution; Zachary Dakota Hulse retains review and merge authority.
- Keep the existing platform display/dummy visible and read-only.

## Local acceptance sequence

1. Reconnect the intended ZDH device; inspect its current project tree and active branch before writing anything.
2. Select and explicitly confirm the local-floor root. Verify the resolved path is within the intended workspace and not a cloud-synced fallback.
3. Run the existing room, workspace, authorization, portal and worker suites from their owning sibling branches.
4. Compose the actual Room Engine with the local workspace and portal; verify actor and display roots remain separate.
5. Start the bounded worker coordinator; verify unique worker identities, bounded queues, copy/test/repeat, fail-closed quality gates and deterministic ternary evidence.
6. Verify that missing authorization, ABSTAIN, DENY, audit failure, mount failure and bridge loss all fail closed and do not publish a false live state.
7. Verify the GPT/platform projection contains aggregate status only and remains non-interactive.
8. Verify leave/close drains workers, unmounts the room and preserves local data; do not delete anything.
9. Capture test output, commit SHA, workflow run IDs, device-side readback and remaining limitations in a new evidence record.

**Acceptance rule:** until those device-side checks are completed, describe the result as a repository handoff/specification, not a deployed Sophia world.
