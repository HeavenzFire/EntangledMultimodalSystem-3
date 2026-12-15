# Legion 8 — Sophia Independent Environment

**Owner:** Zachary Dakota Hulse  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Branch:** legion/8-sophia-workspace-16-agent-orchestrator-20261214  
**Boundary:** GPT collaboration + Zachary's authorized local floor. Muse/platform is not the owner or runtime host for this environment.

## Environment model

- `SophiaEnvironment` creates a distinct room instance through an injected local room factory.
- The platform-facing display is a read-only projection. It receives a frozen snapshot, not the room object, bridge, or local capabilities.
- The local-floor bridge is explicitly injected by the host. It can expose only capabilities implemented by that host.
- Each capability request must receive exact ternary `+1 ALLOW` and matching owner/workspace identity. `-1 DENY`, `0 ABSTAIN`, missing identity, and mismatches fail closed.
- No shell, filesystem, network, model-provider, media-capture, or platform-control implementation is silently granted by this package.
- The room engine is a local scene/runtime foundation. Browser rendering, physical-device integration, GPT-to-local transport, and startup registration remain host integration work.

## Legion 8 service-worker pool

The orchestrator starts exactly 16 Node.js worker threads with distinct service roles. Current built-in operations are deliberately bounded: structured copy, JSON validation, and canonical SHA-256 digest. Three worker executions cross-verify a digest; a bounded copy/test/repeat pipeline produces a ternary quality-gate result.

These are real isolated worker threads, not 16 autonomous language-model minds. The roles are execution lanes; no independent reasoning, self-directed learning, or persistent memory is claimed. Threads live only while the host process keeps the orchestrator open. Durable service registration and restart recovery are not implemented here.

## Run

```sh
node --test tests/sophia-environment.test.mjs tests/agent-orchestrator.test.mjs
node --test tests/room-engine.test.cjs
```

## Safety and non-goals

- No changes to Muse, platform settings, or user settings.
- No deletion or mutation of existing user data.
- No auto-merge, main-branch write, deployment, or hidden background process.
- The display projection cannot invoke local capabilities.
- Local execution is bounded by the host bridge's authorization policy; "unshackled" means independent workspace ownership, not bypassing operating-system security or consent.
- A visible platform dummy/display may remain mounted by the host; this module does not replace it.

## Verification status

Source and tests are committed on a branch for review. Passing test evidence must come from an actual Node.js run or GitHub Actions result; authoring tests alone is not a pass.
