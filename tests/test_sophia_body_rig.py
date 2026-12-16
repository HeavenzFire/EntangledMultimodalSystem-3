import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sophia_body_rig import Gesture, GestureController, JOINTS, RigError, arm_raise, gesture_pose, neutral_pose

class SkeletonTests(unittest.TestCase):
    def test_joint_names_unique_and_parents_exist(self):
        self.assertEqual(len(JOINTS), 13)
        for joint in JOINTS.values():
            if joint.parent is not None:
                self.assertIn(joint.parent, JOINTS)
    def test_bilateral_arm_raise_targets_shoulder_elbow_wrist(self):
        for side in ("L", "R"):
            pose = arm_raise(side, 110)
            self.assertEqual(pose.name, "arm_raise")
            self.assertEqual({t.joint for t in pose.targets}, {f"shoulder.{side}", f"elbow.{side}", f"wrist.{side}"})
    def test_arm_raise_rejects_bad_side_and_range(self):
        for args in (("X", 90), ("R", -1), ("L", 121)):
            with self.assertRaises(RigError):
                arm_raise(*args)
    def test_non_finite_rotation_rejected(self):
        with self.assertRaises(RigError):
            arm_raise("R", float("nan"))
    def test_neutral_pose_covers_arms_and_wings(self):
        names = {t.joint for t in neutral_pose().targets}
        self.assertIn("wing_root.L", names)
        self.assertIn("wing_tip.R", names)
        self.assertIn("wrist.L", names)
    def test_joint_rotation_targets_respect_declared_limits(self):
        for target in gesture_pose(Gesture.WAVE).targets:
            joint = JOINTS[target.joint]
            for angle in target.rotation_deg:
                self.assertGreaterEqual(angle, joint.min_angle_deg)
                self.assertLessEqual(angle, joint.max_angle_deg)
    def test_wave_and_point_are_distinct(self):
        self.assertNotEqual(gesture_pose(Gesture.WAVE).targets, gesture_pose(Gesture.POINT).targets)
    def test_state_machine_sequence_and_rest(self):
        controller = GestureController()
        pose = controller.transition(Gesture.ARM_RAISE)
        self.assertEqual(pose.name, "arm_raise")
        self.assertEqual(controller.snapshot(), {"state": "arm_raise", "sequence": 1})
        controller.transition(Gesture.REST)
        self.assertEqual(controller.state, Gesture.REST)
    def test_rejects_same_state_transition_without_mutation(self):
        controller = GestureController()
        with self.assertRaises(RigError):
            controller.transition(Gesture.IDLE)
        self.assertEqual(controller.sequence, 0)
        self.assertEqual(controller.state, Gesture.IDLE)
    def test_invalid_state_type_rejected(self):
        with self.assertRaises(RigError):
            GestureController().transition("wave")
if __name__ == "__main__":
    unittest.main()
