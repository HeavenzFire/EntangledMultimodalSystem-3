"""Procedural, dependency-free ambient audio engine."""
from __future__ import annotations
from dataclasses import dataclass
import math
import random
from typing import Dict, List, Mapping, Optional, Sequence, Tuple


def db_to_gain(db: float) -> float:
    return 10.0 ** (db / 20.0)


def gain_to_db(gain: float, floor: float = 1e-12) -> float:
    return 20.0 * math.log10(max(abs(gain), floor))


@dataclass(frozen=True)
class ReverbZone:
    """World-space acoustic zone using a parallel feedback-comb reverb."""
    name: str
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    radius: float = 8.0
    wet: float = 0.28
    decay_seconds: float = 1.8
    damping: float = 0.35
    pre_delay_ms: float = 12.0

    def __post_init__(self) -> None:
        if not self.name or self.radius <= 0 or self.decay_seconds < 0:
            raise ValueError("zone name/radius/decay invalid")
        if len(self.center) != 3 or not all(math.isfinite(float(v)) for v in self.center):
            raise ValueError("zone center must contain three finite coordinates")
        if not 0 <= self.wet <= 1 or not 0 <= self.damping <= 1:
            raise ValueError("wet and damping must be in [0, 1]")
        if not 0 <= self.pre_delay_ms <= 500:
            raise ValueError("pre-delay must be in [0, 500] ms")


@dataclass
class AmbientConfig:
    sample_rate: int = 48000
    channels: int = 2
    master_db: float = -18.0
    peak_ceiling_dbfs: float = -1.0
    rms_ceiling_dbfs: float = -18.0
    duck_depth_db: float = 12.0
    duck_threshold: float = 0.012
    duck_attack_ms: float = 8.0
    duck_release_ms: float = 280.0

    def __post_init__(self) -> None:
        if self.sample_rate < 8000 or self.channels not in (1, 2):
            raise ValueError("sample rate must be >=8000; channels must be 1 or 2")
        if not -60 <= self.master_db <= 6:
            raise ValueError("master_db outside [-60, 6]")
        if self.peak_ceiling_dbfs > 0 or self.rms_ceiling_dbfs > 0:
            raise ValueError("loudness ceilings must not exceed 0 dBFS")
        if self.duck_attack_ms <= 0 or self.duck_release_ms <= 0:
            raise ValueError("duck times must be positive")
        if not 0 <= self.duck_depth_db <= 48 or not 0 <= self.duck_threshold <= 1:
            raise ValueError("duck depth must be in [0, 48] dB and threshold in [0, 1]")


class _Comb:
    def __init__(self, size: int) -> None:
        self.buffer = [0.0] * max(2, size)
        self.index = 0
        self.damped = 0.0

    def process(self, value: float, feedback: float, damping: float) -> float:
        out = self.buffer[self.index]
        self.damped = out * (1.0 - damping) + self.damped * damping
        self.buffer[self.index] = value + self.damped * feedback
        self.index = (self.index + 1) % len(self.buffer)
        return out


class _ZoneState:
    def __init__(self, zone: ReverbZone, sample_rate: int) -> None:
        self.zone = zone
        self.sample_rate = sample_rate
        self.combs = [_Comb(int(sample_rate * seconds))
                      for seconds in (0.0297, 0.0371, 0.0411, 0.0437)]
        self.pre = [0.0] * max(1, int(sample_rate * zone.pre_delay_ms / 1000))
        self.pre_index = 0
        self.feedback = [min(0.94, 10 ** (-3 * len(c.buffer) /
                              (sample_rate * max(zone.decay_seconds, 0.05))))
                         for c in self.combs]

    def process(self, sample: float) -> float:
        delayed = self.pre[self.pre_index]
        self.pre[self.pre_index] = sample
        self.pre_index = (self.pre_index + 1) % len(self.pre)
        return sum(c.process(delayed, fb, self.zone.damping)
                   for c, fb in zip(self.combs, self.feedback)) / len(self.combs)


class AmbientAudioEngine:
    """Deterministic procedural ambience, acoustic zones and voice side-chain."""

    def __init__(self, config: Optional[AmbientConfig] = None, seed: int = 48) -> None:
        self.config = config or AmbientConfig()
        self._rng = random.Random(seed)
        self._phase = [0.0, 0.0, 0.0]
        self._noise = [0.0, 0.0, 0.0]
        self._voice_env = 0.0
        self._duck_gain = 1.0
        self._position = (0.0, 0.0, 0.0)
        self._zones: Dict[str, _ZoneState] = {}
        self._samples = 0
        self._peak = self._rms = self._limiter_reduction_db = 0.0

    @property
    def meters(self) -> Mapping[str, float]:
        return {"peak_dbfs": gain_to_db(self._peak),
                "rms_dbfs": gain_to_db(self._rms),
                "limiter_reduction_db": self._limiter_reduction_db,
                "duck_gain": self._duck_gain,
                "rendered_seconds": self._samples / self.config.sample_rate}

    def add_zone(self, zone: ReverbZone) -> None:
        if zone.name in self._zones:
            raise ValueError("duplicate zone: " + zone.name)
        self._zones[zone.name] = _ZoneState(zone, self.config.sample_rate)

    def remove_zone(self, name: str) -> None:
        self._zones.pop(name, None)

    def set_listener_position(self, position: Sequence[float]) -> None:
        if len(position) != 3 or not all(math.isfinite(float(v)) for v in position):
            raise ValueError("listener position must contain three finite coordinates")
        self._position = tuple(float(v) for v in position)

    def render(self, frames: int, voice: Optional[Sequence[float]] = None) -> List[float]:
        """Return interleaved float PCM; voice is mono side-chain input, not mixed."""
        if frames < 0:
            raise ValueError("frames must be non-negative")
        if voice is not None and len(voice) != frames:
            raise ValueError("voice reference must have exactly one sample per frame")
        if voice is not None and not all(math.isfinite(float(v)) for v in voice):
            raise ValueError("voice reference samples must be finite")
        if not frames:
            return []
        sr, channels = self.config.sample_rate, self.config.channels
        master = db_to_gain(self.config.master_db)
        peak_limit = db_to_gain(self.config.peak_ceiling_dbfs)
        rms_limit = db_to_gain(self.config.rms_ceiling_dbfs)
        attack = math.exp(-1.0 / (sr * self.config.duck_attack_ms / 1000))
        release = math.exp(-1.0 / (sr * self.config.duck_release_ms / 1000))
        output: List[float] = []
        peak = sum_sq = 0.0
        zones = list(self._zones.values())

        for i in range(frames):
            activity = abs(float(voice[i])) if voice is not None else 0.0
            coeff = attack if activity > self._voice_env else release
            self._voice_env = coeff * self._voice_env + (1 - coeff) * activity
            target = (db_to_gain(-self.config.duck_depth_db)
                      if self._voice_env >= self.config.duck_threshold else 1.0)
            coeff = attack if target < self._duck_gain else release
            self._duck_gain = coeff * self._duck_gain + (1 - coeff) * target

            t = self._samples / sr
            tones = 0.0
            for j, freq in enumerate((0.071, 0.113, 0.173)):
                drift = 1 + 0.018 * math.sin(2 * math.pi * (0.003 + j * 0.001) * t)
                self._phase[j] = (self._phase[j] + 2 * math.pi * freq * drift / sr) % (2 * math.pi)
                tones += math.sin(self._phase[j] + j * 1.7) * (0.12 / (j + 1))
            white = self._rng.uniform(-1, 1)
            for j, pole in enumerate((0.997, 0.985, 0.93)):
                self._noise[j] = pole * self._noise[j] + (1 - pole) * white
            texture = (2.5 * self._noise[0] + 1.1 * self._noise[1] +
                       0.35 * self._noise[2]) * 0.22
            dry = tones + texture

            wet_sum = weight_sum = 0.0
            for state in zones:
                dx = self._position[0] - state.zone.center[0]
                dy = self._position[1] - state.zone.center[1]
                dz = self._position[2] - state.zone.center[2]
                distance = math.sqrt(dx*dx + dy*dy + dz*dz)
                weight = max(0.0, 1 - distance / state.zone.radius) ** 2
                if weight:
                    wet_sum += state.process(dry) * state.zone.wet * weight
                    weight_sum += weight
            wet = wet_sum / max(1.0, weight_sum)
            sample = (dry * (1 - min(0.85, weight_sum * 0.25)) + wet)
            sample *= master * self._duck_gain
            sample = max(-peak_limit, min(peak_limit, sample))
            peak = max(peak, abs(sample))
            sum_sq += sample * sample
            if channels == 1:
                output.append(sample)
            else:
                side = 0.985 * sample + 0.015 * self._rng.uniform(-abs(sample), abs(sample))
                side = max(-peak_limit, min(peak_limit, side))
                output.extend((sample, side))
            self._samples += 1

        rms = math.sqrt(sum_sq / frames)
        rms_gain = min(1.0, rms_limit / max(rms, 1e-12))
        if rms_gain < 1:
            output = [x * rms_gain for x in output]
        self._peak, self._rms = peak * rms_gain, rms * rms_gain
        self._limiter_reduction_db = max(0.0, gain_to_db(1 / max(rms_gain, 1e-12)))
        return output
