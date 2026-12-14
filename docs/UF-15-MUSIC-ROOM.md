# UF-15 Music Room

## Scope
Privacy-first hybrid playback orchestration. The core accepts local and online adapters concurrently; local playback works with online access disabled. It does not download media, record microphone/system audio, transmit telemetry, or implement advertising.

## Safety and privacy invariants
- Online playback is disabled by default and requires explicit enablement. Disabling it blocks queued online tracks at playback time.
- Local playback requires no network permission.
- Recording is deliberately not implemented. Passing `recording_enabled=True` fails closed; any future recording feature requires a separately reviewed consent, indicator, retention, and deletion design.
- Event ledger entries use `heavenzfire.event.v1` and event type `heavenzfire.music_room.state.v1`. Events contain only action and optional source mode; no track title, URI, user identity, device fingerprint, or listening history.
- Playback adapter errors propagate to the caller. No hidden retries or remote fallback are performed.
- Volume is constrained to [0, 1]. Stop and clear queue are explicit controls.

## Hybrid architecture
The host injects two independent `PlaybackAdapter` implementations: one local/offline and one online. This keeps transport, credentials, codec support, and platform permissions outside the deterministic room controller. Online adapter implementation must enforce host allowlists, TLS, safe media parsing, and provider terms; this repository core does not claim to validate those external controls.

## Mini-worker review record
- Builder: added deterministic queue/controller, dual adapters, explicit online gate, bounded volume, minimal ledger events.
- Tester: added unittest coverage for offline mode, online opt-in and disable race, adapter switching, pause/resume/stop, queue clearing, invalid volume/URI, recording fail-closed, and event minimization.
- Adversary: identified risks around accidental recording, online fallback after disable, event leakage, and unbounded volume; controls are explicit fail-closed checks. Adapter/network implementation remains a separate review boundary.
- Documenter: this contract and its limitations are recorded here.

## Verification
Run from repository root:

```bash
python -m unittest tests.test_music_room -v
```

A green unit suite verifies the pure controller contract only. It does not certify codecs, streaming providers, platform audio devices, accessibility, or production deployment.
