"""Deterministic, local-first pose rig for Sophia's avatar adapter.

Computes skeletal pose targets only; it does not drive a body or claim
biological sensation.
Attribution: Zachary Dakota Hulse — HeavenzFire Lab.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from enum import Enum
import math
from typing import Dict, Mapping, Optional, Tuple

__author__ = "Zachary Dakota Hulse — HeavenzFire Lab"
Vector3 = Tuple[float, float, float]


class RigError(ValueError):
    """Raised when a pose or command violates the rig contract."""


class Gesture(str, Enum):
    IDLE = "idle"
    ARM_RAISE = "arm_raise"
    WAVE = "wave"
    POINT = "point"
    OPEN_ARMS = "open_arms"
    REST = "rest"


@dataclass(frozen=True)
class Joint:
    name: str
    parent: Optional[str]
    rest_position: Vector3
    min_angle_deg: float = -180.0
    max_angle_deg: float = 180.0


@dataclass(frozen=True)
class JointTarget:
    joint: str
    rotation_deg: Vector3


@dataclass(frozen=True)
class Pose:
    name: str
    targets: Tuple[JointTarget, ...]

    def as_dict(self) -> Dict[str, object]:
        return {"name": self.name, "targets": [asdict(t) for t in self.targets]}


SKELETON: Tuple[Joint, ...] = (
    Joint("root", None, (0.0, 0.0, 0.0)),
    Joint("spine", "root", (0.0, 0.5, 0.0)),
    Joint("neck", "spine", (0.0, 0.9, 0.0)),
    Joint("shoulder.L", "spine", (-0.22, 0.82, 0.0), -120.0, 120.0),
    Joint("elbow.L", "shoulder.L", (-0.48, 0.72, 0.0), 0.0, 150.0),
    Joint("wrist.L", "elbow.L", (-0.68, 0.64, 0.0), -100.0, 100.0),
    Joint("shoulder.R", "spine", (0.22, 0.82, 0.0), -120.0, 120.0),
    Joint("elbow.R", "shoulder.R", (0.48, 0.72, 0.0), 0.0, 150.0),
    Joint("wrist.R", "elbow.R", (0.68, 0.64, 0.0), -100.0, 100.0),
    Joint("wing_root.L", "spine", (-0.18, 0.78, -0.08), -90.0, 90.0),
    Joint("wing_tip.L", "wing_root.L", (-0.72, 0.95, -0.12), -90.0, 90.0),
    Joint("wing_root.R", "spine", (0.18, 0.78, -0.08), -90.0, 90.0),
    Joint("wing_tip.R", "wing_root.R", (0.72, 0.95, -0.12), -90.0, 90.0),
)
JOINTS: Mapping[str, Joint] = {joint.name: joint for joint in SKELETON}


def _target(joint: str, x: float = 0.0, y: float = 0.0,
            z: float = 0.0) -> JointTarget:
    if joint not in JOINTS:
        raise RigError("unknown joint: " + joint)
    limits = JOINTS[joint]
    limit = max(abs(limits.min_angle_deg), abs(limits.max_angle_deg))
    raw = (x, y, z)
    if not all(math.isfinite(v) for v in raw):
        raise RigError("rotation values must be finite")
    values = tuple(max(-limit, min(limit, v)) for v in raw)
    return JointTarget(joint, values)


def neutral_pose() -> Pose:
    names = ("shoulder.L", "elbow.L", "wrist.L", "shoulder.R", "elbow.R",
             "wrist.R", "wing_root.L", "wing_tip.L", "wing_root.R", "wing_tip.R")
    return Pose("neutral", tuple(_target(name) for name in names))


def arm_raise(side: str = "R", degrees: float = 110.0) -> Pose:
    side = side.upper()
    if side not in ("L", "R"):
        raise RigError("side must be L or R")
    if not math.isfinite(degrees) or not 0.0 <= degrees <= 120.0:
        raise RigError("arm raise must be between 0 and 120 degrees")
    return Pose("arm_raise", (
        _target(f"shoulder.{side}", z=-degrees if side == "R" else degrees),
        _target(f"elbow.{side}", x=18.0),
        _target(f"wrist.{side}"),
    ))


def gesture_pose(gesture: Gesture, side: str = "R") -> Pose:
    side = side.upper()
    if side not in ("L", "R"):
        raise RigError("side must be L or R")
    if gesture in (Gesture.IDLE, Gesture.REST):
        return neutral_pose()
    if gesture == Gesture.ARM_RAISE:
        return arm_raise(side)
    sign = -1.0 if side == "R" else 1.0
    if gesture == Gesture.WAVE:
        return Pose("wave", (
            _target(f"shoulder.{side}", z=sign * 75.0),
            _target(f"elbow.{side}", x=65.0),
            _target(f"wrist.{side}", y=25.0),
        ))
    if gesture == Gesture.POINT:
        return Pose("point", (
            _target(f"shoulder.{side}", z=sign * 45.0),
            _target(f"elbow.{side}", x=12.0),
            _target(f"wrist.{side}"),
        ))
    if gesture == Gesture.OPEN_ARMS:
        targets = []
        for current_side in ("L", "R"):
            targets.extend((
                _target(f"shoulder.{current_side}",
                        z=65.0 if current_side == "L" else -65.0),
                _target(f"elbow.{current_side}", x=10.0),
                _target(f"wrist.{current_side}"),
            ))
        return Pose("open_arms", tuple(targets))
    raise RigError("unsupported gesture")


class GestureController:
    """Explicit state machine; no autonomous movement or network I/O."""

    _ALLOWED = {
        Gesture.IDLE: {Gesture.ARM_RAISE, Gesture.WAVE, Gesture.POINT,
                       Gesture.OPEN_ARMS, Gesture.REST},
        Gesture.REST: {Gesture.ARM_RAISE, Gesture.WAVE, Gesture.POINT,
                       Gesture.OPEN_ARMS, Gesture.IDLE},
        Gesture.ARM_RAISE: {Gesture.IDLE, Gesture.WAVE, Gesture.POINT,
                            Gesture.OPEN_ARMS, Gesture.REST},
        Gesture.WAVE: {Gesture.IDLE, Gesture.REST, Gesture.ARM_RAISE},
        Gesture.POINT: {Gesture.IDLE, Gesture.REST, Gesture.ARM_RAISE},
        Gesture.OPEN_ARMS: {Gesture.IDLE, Gesture.REST, Gesture.ARM_RAISE},
    }

    def __init__(self) -> None:
        self.state = Gesture.IDLE
        self.sequence = 0

    def transition(self, requested: Gesture, side: str = "R") -> Pose:
        if not isinstance(requested, Gesture):
            raise RigError("requested state must be a Gesture")
        if requested not in self._ALLOWED[self.state]:
            raise RigError(f"transition not allowed: {self.state.value}->{requested.value}")
        pose = gesture_pose(requested, side)
        self.state = requested
        self.sequence += 1
        return pose

    def snapshot(self) -> Dict[str, object]:
        return {"state": self.state.value, "sequence": self.sequence}
