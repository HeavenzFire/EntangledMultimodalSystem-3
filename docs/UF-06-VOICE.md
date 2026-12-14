# UF-06 Voice — implementation contract

Repository: `HeavenzFire/EntangledMultimodalSystem-3`

## Scope and guarantees

- Hybrid routing supports local/offline and explicitly opted-in online providers.
- `local` mode never contacts an online provider.
- `auto` prefers local; remote fallback is impossible unless `allow_remote=True`.
- `online` mode is rejected unless `allow_remote=True`.
- Provider adapters implement the `VoiceProvider` protocol: async `transcribe` and `synthesize`.
- Raw audio and transcript text are passed in-memory only; the service does not persist either.
- Ledger events use `heavenzfire.event.v1` and contain operational metadata only. They never include audio bytes or transcript/speech text.
- Input media types, empty input, audio byte count, and text length are validated before provider invocation.
- Provider errors and task cancellation are not silently converted into successful speech.

## Provider integration

Inject a local adapter backed by a local speech stack (for example, a local Whisper-compatible STT engine and Piper-compatible TTS engine). Inject a remote adapter only when the operator has configured and explicitly enabled that route. Credentials and endpoint URLs belong in environment/configuration owned by the adapter, never in the event ledger.

The core intentionally does not assume a specific STT/TTS vendor, audio device, or cloud endpoint. This keeps offline deployments usable and makes adapters independently testable.

## Shared event contract

Each event has `schema`, `event_id`, `event_type`, `occurred_at`, `component="voice"`, and a metadata-only `payload`. An event sink can be the Unified Field ledger writer. The repository search at implementation time did not locate an existing canonical ledger writer or schema definition, so this module emits the requested versioned envelope through an injected sink rather than inventing a transport or writing to a nonexistent global ledger.

## Integration boundary

Microphone capture, speaker playback, device permissions, wake-word detection, diarization, and real provider adapters are hardware/runtime integration tasks. The core accepts audio bytes and returns synthesized audio bytes; it does not claim to activate a physical microphone or speaker.

## Verification

Run:

```bash
python -m pytest tests/test_voice_service.py -q
```
