import unittest

from src.metaphysical.mathematics.core.persona_rig.argus_rig import (
    ARGUS_RIG,
    BONES,
    FACE_CONTROLS,
    JOINT_LIMITS,
    NEUTRAL_POSE,
    validate_pose,
)


class TestArgusAvatarRig(unittest.TestCase):
    def test_rig_definition_is_structurally_complete(self):
        self.assertEqual(ARGUS_RIG.validate(), ())

    def test_neutral_pose_is_within_all_joint_limits(self):
        self.assertEqual(validate_pose(NEUTRAL_POSE), ())

    def test_full_bilateral_skeleton_and_digits_exist(self):
        names = {bone.name for bone in BONES}
        for side in ("L", "R"):
            for name in (
                f"shoulder_{side}", f"elbow_{side}", f"wrist_{side}",
                f"hip_{side}", f"knee_{side}", f"ankle_{side}", f"toe_{side}",
                f"palm_{side}",
            ):
                self.assertIn(name, names)
            for finger in ("thumb", "index", "middle", "ring", "little"):
                for segment in range(1, 4):
                    self.assertIn(f"{finger}_{segment}_{side}", names)

    def test_face_controls_cover_required_motion(self):
        for control in (
            "jaw_open", "lip_pucker", "cheek_raise_left", "brow_raise_right",
            "eyelid_upper_left", "eye_gaze_yaw", "blink_left", "expression_smile",
        ):
            self.assertIn(control, FACE_CONTROLS)

    def test_invalid_joint_rotation_is_rejected(self):
        self.assertTrue(validate_pose({"elbow_L": (200.0, 0.0, 0.0)}))
        self.assertTrue(validate_pose({"not_a_joint": (0.0, 0.0, 0.0)}))

    def test_joint_limits_exist_for_each_articulated_joint(self):
        self.assertEqual(set(JOINT_LIMITS), set(NEUTRAL_POSE))


if __name__ == "__main__":
    unittest.main()
