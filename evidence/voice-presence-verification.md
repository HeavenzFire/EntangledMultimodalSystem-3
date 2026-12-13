# Voice & Presence — Verification Record

Token: `HF-SOPHIA-ROOM-20261213-V1`
Branch: `feat/sophia-voice-presence`
Verification date: 2026-12-13

## Delivered source

- `src/voice/voice-state.js` — guarded state transitions.
- `src/voice/vad.js` — RMS activity detection with attack/release hysteresis.
- `src/voice/viseme.js` — smoothed mouth/jaw blend values and phoneme hook.
- `src/voice/local-adapters.js` — explicit local adapter contract and loopback endpoint guard.
- `src/voice/spatial-audio.js` — Three.js PositionalAudio wrapper.
- `src/voice/voice-controller.js` — permissioned audio-only capture, device selection, PTT/VAD gating, adapter hooks, speech output, and teardown.
- `src/voice/index.js` — module exports.
- `src/voice/__tests__/voice.test.js` — unit tests.
- `src/voice/README.md` — integration and privacy documentation.

## Claims versus evidence

| Claim | Evidence in source | Verification status |
|---|---|---|
| Microphone requires explicit permission | `start()` invokes `getUserMedia({audio, video:false})` | Source-inspected |
| No recording/upload implementation | No MediaRecorder, fetch, WebSocket, file writer, or upload path in `src/voice/` | Source-inspected |
| PTT gates speech input | `setPushToTalk` and VAD decision in `_tick` | Source-inspected |
| VAD has hysteresis | Separate attack/release thresholds and frame counters | Unit test authored; not executed here |
| Avatar lip-sync hooks exist | Viseme callbacks expose mouthOpen, jawOpen, and viseme | Source-inspected |
| Spatial voice is supported | Wrapper around Three.js PositionalAudio | Source-inspected |
| Local speech engines are required | Adapter requires `local: true`; declared endpoint must be loopback | Unit tests authored; not executed here |
| Shutdown stops tracks and closes context | `stop()` awaits pending permission request, stops tracks, disconnects nodes, closes context | Unit test authored; not executed here |

## Test inventory

The Jest suite covers VAD attack/release, empty-frame handling, invalid thresholds, viseme reset, state transition validation, local-adapter policy, audio-only constraints, and microphone-track teardown.

Run from the repository root:

```bash
npx jest src/voice/__tests__ --runInBand
```

## Explicit limitations

- Jest was not executed in this environment; no passing test result is claimed.
- No browser/hardware microphone test was run.
- No speech recognition or TTS model is bundled. A local engine must be installed and injected by the host.
- The shipped VAD is RMS-based and should not be represented as a neural/noise-robust VAD.
- Spatial playback requires the room to supply a Three.js AudioListener and PositionalAudio instance.
- Browser permission prompts cannot be programmatically cancelled. Shutdown awaits a pending `getUserMedia` request and stops a stream if permission is granted later.

## Verdict

Source implementation and test artifacts are committed to the feature branch. Runtime, acoustic-quality, browser-permission, and local-model integration remain unverified pending execution in the target browser/device environment.
