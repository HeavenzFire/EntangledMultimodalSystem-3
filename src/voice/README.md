# Sophia Voice & Presence

Local-first voice I/O primitives for the Sophia Three.js room. This package deliberately separates browser capture, voice activity detection, local speech engines, avatar visemes, and spatial playback.

## Privacy contract

- Microphone access begins only after an explicit call to `VoiceController.start()`, which triggers the browser permission prompt.
- Capture is audio-only. No `MediaRecorder`, file writer, upload code, fetch, WebSocket, analytics, or remote speech endpoint exists in this module.
- `stop()` cancels the animation loop, disconnects Web Audio nodes, stops every media track, closes the AudioContext, and resets mouth state.
- Speech recognition and synthesis are injected adapters. Each must declare `local: true`; any declared endpoint must be loopback-only. The module does not ship a model or claim speech recognition works without one.
- Device selection is supported through `start({ deviceId })`. Enumerate devices in the host UI after permission is granted, and let the user select one.

## Integration

```js
const { VoiceController, LocalSpeechInput, LocalSpeechOutput, SpatialVoiceOutput, VisemeDriver } = require("./src/voice");

const speechInput = new LocalSpeechInput({
  local: true,
  start: async ({ onText, onPartial }) => localRecognizer.start({ onText, onPartial }),
  stop: () => localRecognizer.stop()
});
const speechOutput = new LocalSpeechOutput({
  local: true,
  start: async ({ text }) => localTts.speak(text),
  stop: () => localTts.stop()
});

const voice = new VoiceController({
  onSpeechStart: () => speechInput.start({ onText: text => handleUtterance(text) }),
  onSpeechEnd: () => speechInput.stop(),
  visemes: new VisemeDriver({ onViseme: frame => avatar.setMouthPose(frame) })
});

// Call from a user gesture; browser permission is explicit.
await voice.start({ deviceId: selectedMicrophoneId });
// Bind pointerdown/pointerup or keydown/keyup to push-to-talk.
voice.setPushToTalk(true);
voice.setPushToTalk(false);
await voice.stop();
```

For synthesis, pass the local speech output to the room's playback scheduler. Create a Three.js `PositionalAudio` with the room's `AudioListener`, then wrap it with `SpatialVoiceOutput` and attach it to Sophia's head or voice anchor.

## VAD and lip sync

`EnergyVAD` uses RMS amplitude with separate attack/release thresholds and frame hysteresis. Tune thresholds for the microphone and environment. It is a lightweight activity detector, not a noise-robust neural VAD. `VisemeDriver` supplies smoothed jaw/mouth-open values; phoneme-aware local TTS can provide explicit viseme labels to improve articulation.

## State model

`idle → requesting → ready ↔ listening → stopping → idle`; failures enter `error`. Illegal transitions throw. Push-to-talk is the transmission gate; VAD can additionally gate speech segments.

## Tests

Run the focused suite with the repository's Jest installation:

```bash
npx jest src/voice/__tests__ --runInBand
```

Browser integration tests still need a real secure context, microphone permission, and supported audio hardware. Unit tests do not claim to validate acoustic quality or a specific local model.


## Consent session and shared event contract

The `VoiceSession` wrapper adds an explicit consent boundary and emits metadata-only
records using `heavenzfire.event.v1`. The `VoiceEventLedger` serializes concurrent
writes, chains each event with Web Crypto SHA-256, rejects transcript/audio-bearing
fields, verifies a chain before replay, and fails closed if Web Crypto is unavailable.

```js
const { VoiceController, VoiceSession, VoiceEventLedger } = require("./src/voice");

const ledger = new VoiceEventLedger({ actor: "local-device" });
const controller = new VoiceController({ speechInput, speechOutput });
const session = new VoiceSession({ controller, ledger });

// Call grantConsent() from a real, explicit user action.
await session.grantConsent();
await session.start({ deviceId: selectedMicrophoneId });
await session.setPushToTalk(true);
await session.setPushToTalk(false);
await session.stop();

// Persist/export only the metadata chain; transcript/audio bytes are never ledger data.
const evidence = ledger.export();
const verifiedEvents = await ledger.replay(evidence);
```

The ledger in this package is an in-memory reference implementation. A host must
persist and synchronize exported envelopes through its own authenticated,
user-controlled storage adapter to make records durable or shared across devices.
This package does not create a network transport, remote sync, or durable store.
Transcript metadata contains only character count, partial/final status, and a
compact language tag. Actual transcript content remains outside the evidence ledger.

Consent is required for capture and PTT. Revocation stops capture. Event-write
failures fail closed for consent, capture startup, and PTT. Playback cancellation
waits for adapter shutdown; playback generations prevent an earlier cancelled
utterance from changing the state of a newer barge-in utterance.
