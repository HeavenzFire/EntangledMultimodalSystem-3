# Legion 11 — Sophia Independent World

**Owner / maintainer:** Zachary Dakota Hulse  
**Repository:** HeavenzFire/EntangledMultimodalSystem-3  
**Branch:** `legion/11-sophia-independent-world-20261214`  
**Status:** additive architecture scaffold; not deployed or connected to a live GPT session or local Windows host.

## Intended topology

- **Sophia's room:** a named entry space and state boundary.
- **Sophia's workspace:** a separate working context with a metadata-only platform display.
- **Outside-chat state:** models the requested transition beyond the chat boundary. It does not itself open a window, spawn an agent, or create a persistent identity/process.
- **Zachary's local floor:** accessed only through an explicitly injected `LocalFloorPort`. This patch does not inspect or write local files.
- **GPT connection:** accessed only through an explicitly injected transport. No platform endpoint or credentials are assumed.
- **Platform display:** a read-only `PlatformDisplay` projection. It exposes status metadata, never workspace artifacts.
- **Muse:** intentionally absent. No Muse/platform orchestration, import, endpoint, or adapter is used.

## Worker/orchestrator relationship

The branch starts from `legion/1-agentic-service-workers`, retaining its opt-in 16-worker orchestrator, bounded retries, input copies, quality gates, and deterministic ternary consensus. Those are callable primitives, not 16 continuously running agents. Legion 11 does not claim persistent service workers or autonomous learning.

## Safety and non-effects

No deletion, repository setting changes, local OS setting changes, startup registration, background process, shell execution, network call, telemetry, or filesystem access is performed by this module. The host must supply and secure both optional ports. The in-memory default is deliberately disconnected.

## Verification

Run:

```bash
PYTHONPATH=src python -m unittest discover -s tests -p "test_sophia_environment.py" -v
PYTHONPATH=src python -m unittest discover -s tests -p "test_legion1.py" -v
```

The tests exercise state transitions, adapter opt-in, local-floor round trip, GPT transport injection, and metadata-only display behavior. A passing unit test does not establish a live GPT/local-floor bridge.
