# W10 Browser Architecture

**Creator: Zachary Dakota Hulse**

## Layers

1. **UI and tab orchestration** — tabs, windows, navigation state, accessibility.
2. **Container isolation** — separate cookies, cache, storage, service workers, permissions, and session state per container.
3. **Navigation and network policy** — URL parsing, request classification, redirect handling, TLS validation delegated to the platform engine, and policy enforcement before requests leave the device.
4. **Privacy engine** — local filter rules, tracker classification, third-party request controls, permission prompts, and auditable exceptions.
5. **Local data** — history, bookmarks, preferences, and encrypted credential-vault integration.
6. **Worker adapters** — narrow capability-based interfaces to Seegool services.
7. **Evidence and verification** — append-only event records and ternary review decisions.

## Security invariants

- Unknown capabilities are denied.
- Third-party tracking requests are blocked by default, subject to explicit, temporary, per-site exceptions.
- First-party requests are not automatically trusted; classification and permissions remain separate.
- TLS certificate errors are never silently bypassed.
- Secrets are never written to logs, history, telemetry, or evidence records.
- Container boundaries cover all site state, not just cookies.
- Browser history and bookmarks remain local unless the user explicitly exports them.
- No fingerprinting, telemetry, ad identifiers, or hidden remote configuration.
- Filter updates are signed or integrity-checked, versioned, reviewable, and reversible.
- Private browsing does not persist history, cookies, cache, or form data after its session ends; downloads require a separate user decision.

## Worker contracts

- W01 Search: receives query text only on explicit user action; no background query collection.
- W08 Identity: owns passkeys, WebAuthn ceremonies, key custody, and recovery. Browser integrates through a narrow adapter.
- W06/W07 MCP: browser exposes only explicitly granted capabilities; registry metadata is not authorization.
- Files/Docs/Maps/Video/Mail/Calendar: each integration declares origin, capability, data scope, and revocation behavior.
- Privacy and Continuity: receive minimal policy events and user-authorized backup/restore requests.

## Rendering-engine decision

The browser shell must use a replaceable, standards-compliant engine adapter. Engine selection requires a separate security, licensing, update-cadence, sandboxing, and platform-support review. Phase 1 does not claim to implement a browser rendering engine.

## Ternary consensus

- +1 AFFIRM: independent reviewer reproduced the tests and found the evidence sufficient.
- 0 NEEDS_EVIDENCE: missing tests, provenance, threat analysis, or compatibility evidence.
- -1 REJECT: a reproducible defect, privacy violation, unsafe permission expansion, or contradictory evidence.

Any -1 blocks. Any unresolved 0 blocks. Required reviewers must affirm before merge. A reviewer cannot approve their own change. Record reviewer, commit, test evidence, rationale, and event hash in the shared `heavenzfire.event.v1` format. Do not fabricate cross-worker approvals.

## Phase 1 exit criteria

- Policy behavior has unit tests.
- Container isolation semantics have unit tests.
- Unknown capabilities fail closed.
- Consensus state transitions are tested.
- No telemetry or fingerprinting code is introduced.
- Engine choice and integration implementations remain explicitly pending until independently reviewed.
