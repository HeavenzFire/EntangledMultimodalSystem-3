# Agent 48 — Ambient Audio Engine

Offline procedural ambience. No network calls, telemetry, cloud assets, or third-party runtime dependencies.

## Capabilities
- Seeded evolving low-frequency tonal beds and filtered-noise texture.
- Mono or interleaved stereo float PCM generation.
- Listener-position-weighted acoustic zones with per-zone wet mix, pre-delay, damping and decay.
- Parallel feedback-comb reverb per zone.
- Voice-reference side-chain ducking with threshold, depth, attack and release controls. Voice is not mixed into output.
- Per-sample peak ceiling and per-render-block RMS ceiling; peak/RMS/duck/limiter meters.

## Quick start
    from src.ambience import AmbientAudioEngine, AmbientConfig, ReverbZone
    engine = AmbientAudioEngine(AmbientConfig(), seed=48)
    engine.add_zone(ReverbZone("cathedral", radius=18, wet=0.55,
                               decay_seconds=3.2, pre_delay_ms=24))
    engine.set_listener_position((2, 0, 1))
    pcm = engine.render(1024, voice=[0.0] * 1024)
    print(engine.meters)

## Engineering limits
- This is algorithmic room approximation, not measured impulse-response convolution.
- RMS safety is enforced per render block; choose callback block sizes within host latency constraints.
- The host must provide normalized mono voice activity/reference samples and route PCM to a local audio backend. This module does not capture a microphone or play audio.
- dBFS limits cannot guarantee safe acoustic SPL at the listener's ear. Downstream device gain and exposure still matter.

Tests: python -m pytest tests/ambience
