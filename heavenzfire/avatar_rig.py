"""Deterministic, privacy-preserving avatar rig core for the Unified Field.
Consumes normalized landmarks from local or remote providers; no device/network I/O.
"""
from dataclasses import dataclass, field
from math import isfinite
from typing import Mapping

EVENT_TYPE = "heavenzfire.event.v1"
AVATAR_EVENT_NAME = "avatar.rig.pose"
MAX_LANDMARKS = 128
MAX_AGE_MS = 2_000
MIN_CONFIDENCE = 0.55


class RigInputError(ValueError):
    """Malformed or unsafe untrusted pose input."""


@dataclass(frozen=True)
class Landmark:
    x: float
    y: float
    z: float = 0.0
    confidence: float = 1.0

    def validate(self):
        if not all(isfinite(v) for v in (self.x, self.y, self.z, self.confidence)):
            raise RigInputError("landmark values must be finite")
        if not 0 <= self.confidence <= 1:
            raise RigInputError("confidence must be within [0, 1]")
        if any(not -2 <= v <= 2 for v in (self.x, self.y, self.z)):
            raise RigInputError("landmark coordinates outside normalized bounds")


@dataclass(frozen=True)
class PoseFrame:
    timestamp_ms: int
    landmarks: Mapping[str, Landmark]
    source: str = "local"

    def validate(self, now_ms: int):
        if not isinstance(self.timestamp_ms, int) or self.timestamp_ms < 0:
            raise RigInputError("timestamp_ms must be a non-negative integer")
        if self.timestamp_ms > now_ms + 250:
            raise RigInputError("pose timestamp is too far in the future")
        if now_ms - self.timestamp_ms > MAX_AGE_MS:
            raise RigInputError("stale pose frame")
        if self.source not in ("local", "remote"):
            raise RigInputError("source must be local or remote")
        if not isinstance(self.landmarks, Mapping) or len(self.landmarks) > MAX_LANDMARKS:
            raise RigInputError("invalid landmark collection")
        for name, point in self.landmarks.items():
            if not isinstance(name, str) or not name or len(name) > 48:
                raise RigInputError("invalid landmark name")
            if not isinstance(point, Landmark):
                raise RigInputError("landmarks must be Landmark values")
            point.validate()


@dataclass(frozen=True)
class RigConfig:
    confidence_threshold: float = MIN_CONFIDENCE
    smoothing: float = 0.35
    max_delta_per_frame: float = 0.25

    def __post_init__(self):
        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError("invalid confidence threshold")
        if not 0 < self.smoothing <= 1:
            raise ValueError("invalid smoothing")
        if not 0 < self.max_delta_per_frame <= 1:
            raise ValueError("invalid max delta")


@dataclass
class AvatarRig:
    """Maps normalized landmarks to bounded, smoothed humanoid rig controls."""
    config: RigConfig = field(default_factory=RigConfig)
    _last: dict = field(default_factory=dict, init=False, repr=False)

    def reset(self):
        self._last.clear()

    def update(self, frame: PoseFrame, *, now_ms: int) -> dict:
        frame.validate(now_ms)
        controls = {}
        for name, point in frame.landmarks.items():
            if point.confidence < self.config.confidence_threshold:
                continue
            controls[f"landmark.{name}.x"] = _clamp((point.x + 1) / 2, 0, 1)
            controls[f"landmark.{name}.y"] = _clamp((point.y + 1) / 2, 0, 1)
            controls[f"landmark.{name}.z"] = _clamp((point.z + 1) / 2, 0, 1)
        if "left_wrist" in frame.landmarks and "right_wrist" in frame.landmarks:
            left, right = frame.landmarks["left_wrist"], frame.landmarks["right_wrist"]
            if min(left.confidence, right.confidence) >= self.config.confidence_threshold:
                controls["arms.spread"] = _clamp(abs(right.x - left.x) / 2, 0, 1)
        if all(k in frame.landmarks for k in ("nose", "left_shoulder", "right_shoulder")):
            nose, left, right = (frame.landmarks[k] for k in ("nose", "left_shoulder", "right_shoulder"))
            if min(nose.confidence, left.confidence, right.confidence) >= self.config.confidence_threshold:
                controls["head.pitch"] = _clamp((nose.y - (left.y + right.y) / 2) * 1.5, -1, 1)
        result = {}
        for key, value in controls.items():
            previous = self._last.get(key, value)
            limited = previous + _clamp(value - previous, -self.config.max_delta_per_frame,
                                         self.config.max_delta_per_frame)
            result[key] = round(_clamp(previous + (limited - previous) * self.config.smoothing, -1, 1), 6)
        self._last.update(result)
        return result


def to_event(frame: PoseFrame, controls: Mapping[str, float], *, event_id: str) -> dict:
    """Build a heavenzfire.event.v1 envelope; never serialize raw landmarks/media."""
    if not isinstance(event_id, str) or not event_id or len(event_id) > 128:
        raise RigInputError("event_id must be a non-empty string up to 128 chars")
    clean = {}
    for key, value in controls.items():
        if not isinstance(key, str) or not isfinite(value):
            raise RigInputError("invalid rig control")
        clean[key] = _clamp(float(value), -1, 1)
    return {"schema": EVENT_TYPE, "event_id": event_id, "event_name": AVATAR_EVENT_NAME,
            "timestamp_ms": frame.timestamp_ms, "source": frame.source,
            "payload": {"controls": clean, "raw_media_included": False}}


def _clamp(value, low, high):
    return max(low, min(high, value))
