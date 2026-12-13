import math
import pytest
from src.ambience import AmbientAudioEngine, AmbientConfig, ReverbZone


def test_seeded_output_is_deterministic_and_stereo_interleaved():
    a, b = AmbientAudioEngine(seed=48), AmbientAudioEngine(seed=48)
    left, right = a.render(2048), b.render(2048)
    assert left == right and len(left) == 4096
    assert any(abs(x) > 1e-7 for x in left)


def test_mono_and_empty_render():
    engine = AmbientAudioEngine(AmbientConfig(channels=1))
    assert engine.render(0) == []
    assert len(engine.render(256)) == 256


def test_zone_validation_duplicate_and_position():
    engine = AmbientAudioEngine()
    with pytest.raises(ValueError):
        ReverbZone("invalid", radius=0)
    zone = ReverbZone("hall", wet=0.7, decay_seconds=2.4)
    engine.add_zone(zone)
    with pytest.raises(ValueError):
        engine.add_zone(zone)
    engine.set_listener_position((1, 0, 0))
    assert len(engine.render(4096)) == 8192
    engine.remove_zone("hall")


def test_voice_sidechain_ducks_ambience():
    config = AmbientConfig(duck_depth_db=18, duck_threshold=0.01,
                           duck_attack_ms=2, duck_release_ms=500)
    engine = AmbientAudioEngine(config, seed=4)
    engine.render(128)
    before = engine.meters["duck_gain"]
    engine.render(4096, voice=[0.5] * 4096)
    assert engine.meters["duck_gain"] < before
    assert engine.meters["duck_gain"] < 0.3


def test_peak_and_block_rms_ceilings():
    config = AmbientConfig(master_db=6, peak_ceiling_dbfs=-3, rms_ceiling_dbfs=-20)
    engine = AmbientAudioEngine(config, seed=99)
    pcm = engine.render(48000)
    assert max(abs(x) for x in pcm) <= 10 ** (-3 / 20) + 1e-12
    rms = math.sqrt(sum(x*x for x in pcm) / len(pcm))
    assert rms <= 10 ** (-20 / 20) + 1e-12
    assert engine.meters["peak_dbfs"] <= -3 + 1e-6
    assert engine.meters["rms_dbfs"] <= -20 + 1e-6


def test_invalid_voice_buffer_rejected():
    with pytest.raises(ValueError):
        AmbientAudioEngine().render(32, voice=[0.0])


def test_rejects_nonfinite_voice_and_invalid_zone_geometry():
    with pytest.raises(ValueError):
        AmbientAudioEngine().render(2, voice=[0.0, float("nan")])
    with pytest.raises(ValueError):
        ReverbZone("bad-center", center=(0.0, float("inf")))
    with pytest.raises(ValueError):
        ReverbZone("bad-predelay", pre_delay_ms=900)
