"""Movement rig definition for the ARGUS persona.

This module defines rig data and control limits only. It deliberately does not
load voice models, likeness assets, external identities, or modify shared avatar
classes. A real skinned-mesh bind requires the persona's actual mesh asset.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Tuple


AUTHOR = "Zachary Dakota Hulse"
PERSONA_ID = "seegool.worker.11.argus"
PERSONA_ROLE = "Monitoring & Watch"
RIG_TEMPLATE_ID = "heavenzfire.humanoid.rig.v1"
UNITS = "degrees"
NEUTRAL_CENTER_OF_MASS = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Bone:
    name: str
    parent: str | None
    rest_position: Tuple[float, float, float]


@dataclass(frozen=True)
class JointLimit:
    x: Tuple[float, float] = (-30.0, 30.0)
    y: Tuple[float, float] = (-30.0, 30.0)
    z: Tuple[float, float] = (-30.0, 30.0)

    def contains(self, rotation: Tuple[float, float, float]) -> bool:
        return all(
            lower <= value <= upper
            for value, (lower, upper) in zip(rotation, (self.x, self.y, self.z))
        )


def _bone(name: str, parent: str | None, xyz: Tuple[float, float, float]) -> Bone:
    return Bone(name=name, parent=parent, rest_position=xyz)


def _build_bones() -> Tuple[Bone, ...]:
    bones = [
        _bone("root", None, (0.0, 0.0, 0.0)),
        _bone("pelvis", "root", (0.0, 0.95, 0.0)),
        _bone("spine_01", "pelvis", (0.0, 1.10, 0.0)),
        _bone("spine_02", "spine_01", (0.0, 1.28, 0.0)),
        _bone("chest", "spine_02", (0.0, 1.48, 0.0)),
        _bone("neck", "chest", (0.0, 1.68, 0.0)),
        _bone("head", "neck", (0.0, 1.82, 0.0)),
    ]
    for side, sign in (("L", -1.0), ("R", 1.0)):
        bones.extend(
            [
                _bone(f"clavicle_{side}", "chest", (sign * 0.12, 1.60, 0.0)),
                _bone(f"shoulder_{side}", f"clavicle_{side}", (sign * 0.22, 1.58, 0.0)),
                _bone(f"elbow_{side}", f"shoulder_{side}", (sign * 0.48, 1.34, 0.0)),
                _bone(f"wrist_{side}", f"elbow_{side}", (sign * 0.68, 1.12, 0.0)),
                _bone(f"palm_{side}", f"wrist_{side}", (sign * 0.73, 1.08, 0.02)),
                _bone(f"hip_{side}", "pelvis", (sign * 0.12, 0.90, 0.0)),
                _bone(f"knee_{side}", f"hip_{side}", (sign * 0.13, 0.50, 0.02)),
                _bone(f"ankle_{side}", f"knee_{side}", (sign * 0.13, 0.10, 0.0)),
                _bone(f"toe_{side}", f"ankle_{side}", (sign * 0.13, 0.04, 0.16)),
            ]
        )
        for finger, spread in (
            ("thumb", -0.045),
            ("index", -0.030),
            ("middle", -0.010),
            ("ring", 0.012),
            ("little", 0.034),
        ):
            parent = f"palm_{side}"
            for segment in range(1, 4):
                name = f"{finger}_{segment}_{side}"
                bones.append(
                    _bone(
                        name,
                        parent,
                        (sign * (0.75 + 0.045 * segment), 1.06, spread),
                    )
                )
                parent = name
    return tuple(bones)


BONES = _build_bones()
BONE_NAMES = frozenset(bone.name for bone in BONES)


def _joint_limits() -> Dict[str, JointLimit]:
    limits: Dict[str, JointLimit] = {
        "root": JointLimit((-20, 20), (-180, 180), (-25, 25)),
        "pelvis": JointLimit((-20, 20), (-35, 35), (-20, 20)),
        "spine_01": JointLimit((-15, 15), (-20, 20), (-15, 15)),
        "spine_02": JointLimit((-15, 15), (-25, 25), (-15, 15)),
        "chest": JointLimit((-20, 20), (-35, 35), (-20, 20)),
        "neck": JointLimit((-35, 35), (-65, 65), (-40, 40)),
        "head": JointLimit((-35, 35), (-80, 80), (-45, 45)),
    }
    for side in ("L", "R"):
        limits.update(
            {
                f"shoulder_{side}": JointLimit((-110, 110), (-100, 100), (-100, 100)),
                f"elbow_{side}": JointLimit((-5, 145), (-10, 10), (-10, 10)),
                f"wrist_{side}": JointLimit((-70, 70), (-45, 45), (-35, 35)),
                f"hip_{side}": JointLimit((-110, 40), (-45, 45), (-45, 45)),
                f"knee_{side}": JointLimit((0, 145), (-10, 10), (-10, 10)),
                f"ankle_{side}": JointLimit((-35, 45), (-20, 20), (-20, 20)),
                f"toe_{side}": JointLimit((-40, 60), (-10, 10), (-10, 10)),
                f"clavicle_{side}": JointLimit((-25, 25), (-25, 25), (-20, 20)),
            }
        )
        for finger in ("thumb", "index", "middle", "ring", "little"):
            for segment in range(1, 4):
                limits[f"{finger}_{segment}_{side}"] = JointLimit(
                    (-5, 95), (-25, 25), (-25, 25)
                )
    return limits


JOINT_LIMITS: Mapping[str, JointLimit] = _joint_limits()

FACE_CONTROLS = frozenset(
    {
        "jaw_open",
        "jaw_forward",
        "lip_pucker",
        "lip_funnel",
        "lip_corner_left",
        "lip_corner_right",
        "cheek_raise_left",
        "cheek_raise_right",
        "brow_raise_left",
        "brow_raise_right",
        "brow_furrow",
        "eyelid_upper_left",
        "eyelid_upper_right",
        "eyelid_lower_left",
        "eyelid_lower_right",
        "eye_gaze_yaw",
        "eye_gaze_pitch",
        "blink_left",
        "blink_right",
        "expression_neutral",
        "expression_smile",
        "expression_frown",
        "expression_concern",
        "expression_focus",
    }
)

HAND_GESTURES = frozenset({"open", "grip", "point"})
MOVEMENT_ACTIONS = frozenset(
    {"walk", "turn", "reach", "gesture", "speak", "express"}
)

NEUTRAL_POSE: Mapping[str, Tuple[float, float, float]] = {
    name: (0.0, 0.0, 0.0) for name in JOINT_LIMITS
}


@dataclass(frozen=True)
class RigDefinition:
    persona_id: str = PERSONA_ID
    role: str = PERSONA_ROLE
    template_id: str = RIG_TEMPLATE_ID
    bones: Tuple[Bone, ...] = BONES
    joint_limits: Mapping[str, JointLimit] = None  # type: ignore[assignment]
    face_controls: frozenset[str] = FACE_CONTROLS
    hand_gestures: frozenset[str] = HAND_GESTURES
    movement_actions: frozenset[str] = MOVEMENT_ACTIONS
    neutral_center_of_mass: Tuple[float, float, float] = NEUTRAL_CENTER_OF_MASS

    def __post_init__(self) -> None:
        if self.joint_limits is None:
            object.__setattr__(self, "joint_limits", JOINT_LIMITS)

    def validate(self) -> Tuple[str, ...]:
        errors = []
        names = {bone.name for bone in self.bones}
        if len(names) != len(self.bones):
            errors.append("duplicate bone names")
        for bone in self.bones:
            if bone.parent is not None and bone.parent not in names:
                errors.append(f"missing parent for {bone.name}")
        if set(self.joint_limits) != names.intersection(self.joint_limits):
            errors.append("joint limits reference unknown bones")
        required = {"root", "pelvis", "spine_01", "spine_02", "chest", "neck", "head"}
        if not required.issubset(names):
            errors.append("incomplete axial skeleton")
        for side in ("L", "R"):
            required_side = {
                f"shoulder_{side}", f"elbow_{side}", f"wrist_{side}",
                f"hip_{side}", f"knee_{side}", f"ankle_{side}", f"toe_{side}",
                f"palm_{side}",
            }
            if not required_side.issubset(names):
                errors.append(f"incomplete {side} limb/hand")
            for finger in ("thumb", "index", "middle", "ring", "little"):
                for segment in range(1, 4):
                    if f"{finger}_{segment}_{side}" not in names:
                        errors.append(f"missing {finger} segment {segment} {side}")
        if not {"jaw_open", "eye_gaze_yaw", "eye_gaze_pitch", "blink_left", "blink_right"}.issubset(self.face_controls):
            errors.append("incomplete face controls")
        if not {"open", "grip", "point"}.issubset(self.hand_gestures):
            errors.append("incomplete hand gestures")
        if not {"walk", "turn", "reach", "gesture", "speak", "express"}.issubset(self.movement_actions):
            errors.append("incomplete movement action set")
        for name, limit in self.joint_limits.items():
            if name not in names:
                errors.append(f"joint limit for unknown bone: {name}")
            for lower, upper in (limit.x, limit.y, limit.z):
                if lower > upper:
                    errors.append(f"invalid joint range: {name}")
        for name, rotation in NEUTRAL_POSE.items():
            if name in self.joint_limits and not self.joint_limits[name].contains(rotation):
                errors.append(f"neutral pose violates limit: {name}")
        return tuple(errors)


ARGUS_RIG = RigDefinition()


def validate_pose(pose: Mapping[str, Tuple[float, float, float]]) -> Tuple[str, ...]:
    """Return errors for unknown joints or rotations outside natural limits."""
    errors = []
    for name, rotation in pose.items():
        limit = JOINT_LIMITS.get(name)
        if limit is None:
            errors.append(f"unknown joint: {name}")
        elif not limit.contains(rotation):
            errors.append(f"joint rotation outside limit: {name}")
    return tuple(errors)
