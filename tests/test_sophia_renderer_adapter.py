import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sophia_body_rig import Gesture, gesture_pose
from sophia_renderer_adapter import (
    AdapterContractError, RendererCapabilities, validate_capabilities, validate_pose_command,
)


def command(**overrides):
    value = {
        "protocol": "heavenzfire.avatar.rig.v1",
        "type": "pose.command",
        "session": "session-123",
        "sequence": 1,
        "request_id": "request-1",
        "issued_at_ms": 1000,
        "expires_at_ms": 2000,
        "pose": {"name": "wave", "targets": [
            {"joint": "shoulder.R", "rotation_deg": [0, 0, -75]},
            {"joint": "elbow.R", "rotation_deg": [65, 0, 0]},
            {"joint": "wrist.R", "rotation_deg": [0, 25, 0]},
        ]},
    }
    value.update(overrides)
    return value


class PoseCommandTests(unittest.TestCase):
    def valid(self, envelope=None, **kwargs):
        return validate_pose_command(
            envelope or command(), actual_origin="https://muse.ai",
            expected_origin="https://muse.ai", established_session_id="session-123",
            consent_active=True, now_ms=1500, last_sequence=0, **kwargs,
        )

    def test_accepts_exact_origin_active_session_and_fresh_sequence(self):
        pose = self.valid()
        self.assertEqual(pose.name, "wave")
        self.assertEqual(len(pose.targets), 3)

    def test_rejects_origin_mismatch_wildcard_or_missing_consent(self):
        for actual, expected, consent in (
            ("https://evil.example", "https://muse.ai", True),
            ("*", "*", True),
            ("https://muse.ai", "https://muse.ai", False),
        ):
            with self.assertRaises(AdapterContractError):
                validate_pose_command(command(), actual_origin=actual, expected_origin=expected,
                    established_session_id="session-123", consent_active=consent,
                    now_ms=1500, last_sequence=0)

    def test_rejects_wrong_session_replay_and_expired_command(self):
        with self.assertRaises(AdapterContractError):
            validate_pose_command(command(), actual_origin="https://muse.ai", expected_origin="https://muse.ai",
                established_session_id="different", consent_active=True, now_ms=1500, last_sequence=0)
        with self.assertRaises(AdapterContractError):
            validate_pose_command(command(), actual_origin="https://muse.ai", expected_origin="https://muse.ai",
                established_session_id="session-123", consent_active=True, now_ms=1500, last_sequence=1)
        expired = command(expires_at_ms=900)
        with self.assertRaises(AdapterContractError):
            self.valid(expired)
        boundary = command(expires_at_ms=1500)
        with self.assertRaises(AdapterContractError):
            self.valid(boundary)

    def test_rejects_long_ttl_unknown_fields_and_unknown_joint(self):
        with self.assertRaises(AdapterContractError):
            self.valid(command(expires_at_ms=3000))
        with self.assertRaises(AdapterContractError):
            self.valid(command(untrusted_extra="x"))
        bad_pose = {"name":"wave","targets":[{"joint":"unknown","rotation_deg":[0,0,0]}]}
        with self.assertRaises(AdapterContractError):
            self.valid(command(pose=bad_pose))

    def test_rejects_non_finite_and_out_of_range_rotation(self):
        for angles in ([float("nan"), 0, 0], [0, 0, -181]):
            bad_pose = {"name":"wave","targets":[{"joint":"shoulder.R","rotation_deg":angles}]}
            with self.assertRaises(AdapterContractError):
                self.valid(command(pose=bad_pose))

    def test_rejects_duplicate_joint_targets(self):
        item = {"joint":"shoulder.R","rotation_deg":[0,0,0]}
        with self.assertRaises(AdapterContractError):
            self.valid(command(pose={"name":"wave","targets":[item,item]}))


class RendererCapabilityTests(unittest.TestCase):
    def test_complete_unique_bone_map_is_accepted(self):
        mapping = {name: "host_" + name.replace(".", "_") for name in (
            "root","spine","neck","shoulder.L","elbow.L","wrist.L",
            "shoulder.R","elbow.R","wrist.R","wing_root.L","wing_tip.L",
            "wing_root.R","wing_tip.R")}
        validate_capabilities(RendererCapabilities(mapping, supports_wings=True))

    def test_duplicate_or_missing_bone_mapping_is_rejected(self):
        with self.assertRaises(AdapterContractError):
            validate_capabilities(RendererCapabilities({"shoulder.L":"same","elbow.L":"same"}))
        with self.assertRaises(AdapterContractError):
            validate_capabilities(RendererCapabilities({"shoulder.L":"arm.L"}), pose=gesture_pose(Gesture.WAVE))

    def test_renderer_convention_must_be_explicit(self):
        with self.assertRaises(AdapterContractError):
            validate_capabilities(RendererCapabilities({"shoulder.L":"arm.L"}, rotation_convention="quaternion_unknown"),
                                  pose=gesture_pose(Gesture.WAVE))


if __name__ == "__main__":
    unittest.main()
