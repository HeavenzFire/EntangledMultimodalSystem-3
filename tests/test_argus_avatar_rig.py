import unittest

from src.metaphysical.mathematics.core.persona_rig.argus_rig import (
    ARGUS_RIG,
    BONES,
    FACE_CONTROLS,
    JOINT_LIMITS,
    NEUTRAL_POSE,
    RigController,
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

    def test_every_bone_has_a_joint_limit(self):
        self.assertEqual({bone.name for bone in BONES}, set(JOINT_LIMITS))

    def test_hand_gestures_are_independent_and_supported(self):
        rig = RigController()
        rig.set_hand_gesture("L", "point")
        rig.set_hand_gesture("R", "grip")
        self.assertEqual(rig.active_gestures, {"L": "point", "R": "grip"})
        self.assertEqual(rig.pose["index_1_L"], (0.0, 0.0, 0.0))
        self.assertEqual(rig.pose["middle_1_R"], (75.0, 0.0, 0.0))

    def test_face_control_range_is_enforced(self):
        rig = RigController()
        rig.set_face_control("blink_left", 1.0)
        with self.assertRaises(ValueError):
            rig.set_face_control("blink_left", 1.5)


if __name__ == "__main__":
    unittest.main()
