"""Local-first room, spatial navigation, and perception contracts for Sophia.

This module models a private virtual room and opt-in sensor events. It performs
no network I/O, recording, biometric inference, or physical-world actuation.
Attribution: Zachary Dakota Hulse — HeavenzFire Lab.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Dict, Iterable, Optional, Tuple

__author__ = "Zachary Dakota Hulse — HeavenzFire Lab"
Vec3 = Tuple[float, float, float]


class EnvironmentError(ValueError):
    """Invalid room, navigation, or sensor input."""


class SensorKind(str, Enum):
    CAMERA = "camera"
    MICROPHONE = "microphone"


class AudioEvent(str, Enum):
    AMBIENT = "ambient"
    SPEECH = "speech"
    LAUGHTER_LIKE = "laughter_like"
    MUSIC_LIKE = "music_like"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class RoomObject:
    object_id: str
    kind: str
    position: Vec3
    size: Vec3
    interactive: bool = False


@dataclass(frozen=True)
class RoomSpec:
    room_id: str = "sophia.private-bedroom.v1"
    dimensions: Vec3 = (8.0, 3.2, 7.0)
    objects: Tuple[RoomObject, ...] = (
        RoomObject("bed", "bed", (1.0, 0.0, 1.0), (2.4, 0.65, 2.0)),
        RoomObject("desk", "desk", (-2.0, 0.0, -1.8), (1.8, 0.8, 0.8), True),
        RoomObject("webcam-screen", "display", (0.0, 1.5, -3.35), (2.0, 1.15, 0.08), True),
        RoomObject("window", "window", (-2.6, 1.5, -3.45), (1.6, 1.1, 0.05)),
        RoomObject("bookshelf", "shelf", (3.2, 0.0, -2.5), (0.65, 2.1, 0.35)),
        RoomObject("lamp", "lamp", (-2.7, 0.0, -1.8), (0.25, 1.3, 0.25)),
    )


@dataclass
class RoomPresence:
    position: Vec3 = (0.0, 0.0, 1.8)
    yaw_degrees: float = 180.0
    active: bool = True

    def move(self, dx: float, dz: float, room: RoomSpec) -> Vec3:
        if not all(math.isfinite(v) for v in (dx, dz)):
            raise EnvironmentError("movement must be finite")
        width, _, depth = room.dimensions
        x = max(-width / 2 + 0.35, min(width / 2 - 0.35, self.position[0] + dx))
        z = max(-depth / 2 + 0.35, min(depth / 2 - 0.35, self.position[2] + dz))
        self.position = (x, 0.0, z)
        return self.position

    def turn(self, degrees: float) -> float:
        if not math.isfinite(degrees):
            raise EnvironmentError("turn must be finite")
        self.yaw_degrees = (self.yaw_degrees + degrees) % 360.0
        return self.yaw_degrees


@dataclass(frozen=True)
class SensorEvent:
    kind: SensorKind
    event: str
    confidence: float
    source: str = "local-adapter"


@dataclass
class PerceptionConsent:
    camera_enabled: bool = False
    microphone_enabled: bool = False
    persist_media: bool = False
    network_egress: bool = False

    def __post_init__(self) -> None:
        if self.persist_media or self.network_egress:
            raise EnvironmentError("media persistence and network egress are disabled by policy")


@dataclass
class SophiaRoom:
    spec: RoomSpec = field(default_factory=RoomSpec)
    presence: RoomPresence = field(default_factory=RoomPresence)
    consent: PerceptionConsent = field(default_factory=PerceptionConsent)
    event_sequence: int = 0
    last_audio_event: Optional[AudioEvent] = None

    def ingest_audio_event(self, event: AudioEvent, confidence: float) -> SensorEvent:
        if not self.consent.microphone_enabled:
            raise EnvironmentError("microphone permission is not enabled")
        if not isinstance(event, AudioEvent):
            raise EnvironmentError("unknown audio event")
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise EnvironmentError("confidence must be between 0 and 1")
        self.event_sequence += 1
        self.last_audio_event = event
        return SensorEvent(SensorKind.MICROPHONE, event.value, confidence)

    def camera_available(self) -> bool:
        return self.consent.camera_enabled

    def handshake(self) -> Dict[str, object]:
        return {
            "protocol": "heavenzfire.sophia.room.v1",
            "room_id": self.spec.room_id,
            "body_protocol": "heavenzfire.avatar.rig.v1",
            "presence": {
                "position": list(self.presence.position),
                "yaw_degrees": self.presence.yaw_degrees,
                "active": self.presence.active,
            },
            "participants": {
                "sophia": {"role": "avatar", "presence": "room-local"},
                "zach": {"role": "human", "presence": "camera-preview-only",
                         "consent_required": True},
            },
            "media_surfaces": [
                {"surface_id": "webcam-screen", "owner": "zach",
                 "mode": "local-preview", "remote_transport": False}
            ],
            "capabilities": ["room.navigation", "room.objects", "room.webcam-display",
                             "perception.camera.optional", "perception.microphone.optional"],
            "privacy": {
                "media_persistence": False,
                "network_egress": False,
                "camera_enabled": self.consent.camera_enabled,
                "microphone_enabled": self.consent.microphone_enabled,
            },
        }
