# Sophia Local Runtime — Zachary Dakota Hulse

This is the local-floor runtime contract for Sophia. It is separate from the
existing UnifiedField workspace until adapters have been verified. It does not
claim that the live UI, inference model, camera, voice, or WebMCP tools are running.

## Execution model
- Local-only mode; configured service URLs must resolve to loopback.
- The module performs bounded HTTP health probes and returns PASS, FAIL, UNKNOWN.
- A failed probe is not a task timeout and never kills a service.
- Recovery is advisory and non-destructive. Inspect process ownership first.
- Runtime health is observational; it does not execute DeviceBridge tasks.

## Permissions
| Capability | Default |
|---|---|
| Health and Project Atlas read | Allow (read-only) |
| DeviceBridge read | Paired KEYRING1 grant required |
| DeviceBridge task submission | Explicit user consent + paired grant |
| WebMCP registration | Browser-owned; independently verify |
| Camera / microphone | Deny until user opt-in |
| Physical actuation | Deny |

Never persist DeviceBridge bearer grants in source, config, logs, or Git.
DeviceBridge owns pairing and authorization. Grants are passed only at point of use.

## Integration points
### DeviceBridge
- Local health endpoint: http://127.0.0.1:18766/health (per local execution
  record; verify listener before relying on it).
- Authenticated task routes remain owned by DeviceBridge. Use its fixed task
  catalog and paired grant; no shell strings or caller-defined process args.
- Pairing grants and task history are documented as process-memory state;
  do not assume restart durability.

### WebMCP
- Registration belongs in the browser secure document through
  document.modelContext.registerTool().
- A healthy server does not prove browser registration or tool availability.
- Browser registration, authentication, and invocation need separate tests.
- Current status from this module is UNKNOWN / not registered.

### Existing local services
- Digital Brain: 127.0.0.1:8797/api/health.
- Avatar Body: 127.0.0.1:8799/health; physical actuation remains disabled.
- DeviceBridge: 127.0.0.1:18766/health.
- PeerLink 18990 and Orchestrator 18797 have observed listeners, but their
  health paths are not assumed. Add probes only after inspecting route contracts.

## Tests
Run: node --test Sophia/sophia-local-runtime.test.cjs

## Evidence boundary
The module and unit tests are code-level evidence, not proof that Windows
services are currently running. The existing local workspace has separate
files and uncommitted changes; integrate deliberately, never overwrite blindly.

Attribution: Zachary Dakota Hulse
