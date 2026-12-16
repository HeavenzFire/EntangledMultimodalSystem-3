"""Fail-closed renderer boundary for the canonical Sophia 13-joint rig.

This validates local pose commands and host bone-map declarations. It does not
connect to Muse, Meta, a browser renderer, sensors, or a medical system.
Attribution: Zachary Dakota Hulse — HeavenzFire Lab.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Protocol

from sophia_body_rig import JOINTS, JointTarget, Pose

__author__ = "Zachary Dakota Hulse — HeavenzFire Lab"
PROTOCOL = "heavenzfire.avatar.rig.v1"
POSE_NAMES = {"neutral", "arm_raise", "wave", "point", "open_arms", "rest"}
MAX_TTL_MS = 1500


class AdapterContractError(ValueError):
    """Pose command or renderer capability violates the local adapter contract."""


@dataclass(frozen=True)
class RendererCapabilities:
    bone_map: Mapping[str, str]
    rotation_unit: str = "degrees"
    rotation_convention: str = "local_euler_xyz"
    handedness: str = "right"
    supports_wings: bool = False


@dataclass(frozen=True)
class RendererReceipt:
    request_id: str
    sequence: int
    status: str  # accepted | rendered | completed | rejected
    reason: str = ""


class RendererAdapter(Protocol):
    """Host-owned renderer contract. A real implementation must be authorized."""

    def capabilities(self) -> RendererCapabilities: ...
    def apply_pose(self, pose: Pose, *, request_id: str, sequence: int) -> RendererReceipt: ...


def validate_capabilities(capabilities: RendererCapabilities, *, pose: Pose | None = None) -> None:
    if not isinstance(capabilities, RendererCapabilities):
        raise AdapterContractError("renderer capabilities are required")
    if capabilities.rotation_unit != "degrees" or capabilities.rotation_convention != "local_euler_xyz":
        raise AdapterContractError("renderer rotation convention must be explicitly normalized to local_euler_xyz degrees")
    if capabilities.handedness != "right":
        raise AdapterContractError("renderer handedness requires an explicit conversion adapter")
    mapping = dict(capabilities.bone_map)
    if any(joint not in JOINTS for joint in mapping):
        raise AdapterContractError("bone map contains an unknown canonical joint")
    if any(not isinstance(host, str) or not host.strip() for host in mapping.values()):
        raise AdapterContractError("every mapped host bone must have a non-empty identifier")
    if len(set(mapping.values())) != len(mapping):
        raise AdapterContractError("multiple canonical joints cannot map to the same host bone")
    required = {target.joint for target in pose.targets} if pose else set(JOINTS)
    if not capabilities.supports_wings:
        required = {joint for joint in required if not joint.startswith("wing_")}
    missing = required - set(mapping)
    if missing:
        raise AdapterContractError("renderer bone map is incomplete: " + ",".join(sorted(missing)))


def validate_pose_command(
    envelope: Mapping[str, object],
    *,
    actual_origin: str,
    expected_origin: str,
    established_session_id: str,
    consent_active: bool,
    now_ms: int,
    last_sequence: int,
) -> Pose:
    """Validate an extension-origin-bound command before a host renderer sees it."""
    required = {"protocol", "type", "session", "sequence", "request_id",
                "issued_at_ms", "expires_at_ms", "pose"}
    if not isinstance(envelope, Mapping) or set(envelope) != required:
        raise AdapterContractError("pose command fields do not match rig protocol v1")
    if envelope["protocol"] != PROTOCOL or envelope["type"] != "pose.command":
        raise AdapterContractError("unsupported avatar rig protocol or message type")
    if not actual_origin or actual_origin != expected_origin or "*" in actual_origin:
        raise AdapterContractError("trusted browser origin does not match the exact approved origin")
    if not consent_active:
        raise AdapterContractError("explicit consent is not active")
    if not established_session_id or envelope["session"] != established_session_id:
        raise AdapterContractError("pose command is not bound to the established handshake session")
    sequence = envelope["sequence"]
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence <= last_sequence:
        raise AdapterContractError("pose sequence must increase monotonically")
    issued, expires = envelope["issued_at_ms"], envelope["expires_at_ms"]
    for name, value in (("issued_at_ms", issued), ("expires_at_ms", expires), ("now_ms", now_ms)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise AdapterContractError(name + " must be a non-negative integer")
    if expires <= issued or expires - issued > MAX_TTL_MS or now_ms < issued or now_ms >= expires:
        raise AdapterContractError("pose command is expired, not yet valid, or exceeds maximum TTL")
    request_id = envelope["request_id"]
    if not isinstance(request_id, str) or not request_id.strip() or len(request_id) > 128:
        raise AdapterContractError("request_id must be a bounded non-empty string")
    raw_pose = envelope["pose"]
    if not isinstance(raw_pose, Mapping) or set(raw_pose) != {"name", "targets"}:
        raise AdapterContractError("pose must contain exactly name and targets")
    name, raw_targets = raw_pose["name"], raw_pose["targets"]
    if name not in POSE_NAMES or not isinstance(raw_targets, list) or not 1 <= len(raw_targets) <= len(JOINTS):
        raise AdapterContractError("unknown pose name or invalid target count")
    targets = []
    seen = set()
    for item in raw_targets:
        if not isinstance(item, Mapping) or set(item) != {"joint", "rotation_deg"}:
            raise AdapterContractError("each target must contain exactly joint and rotation_deg")
        joint, angles = item["joint"], item["rotation_deg"]
        if not isinstance(joint, str) or joint not in JOINTS or joint in seen:
            raise AdapterContractError("unknown or duplicate canonical joint")
        if not isinstance(angles, (list, tuple)) or len(angles) != 3:
            raise AdapterContractError("rotation_deg must contain exactly three axes")
        values = tuple(angles)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            raise AdapterContractError("rotation axes must be finite numeric values")
        limits = JOINTS[joint]
        if any(v < limits.min_angle_deg or v > limits.max_angle_deg for v in values):
            raise AdapterContractError("rotation target exceeds canonical joint limits")
        seen.add(joint)
        targets.append(JointTarget(joint, values))
    return Pose(str(name), tuple(targets))
