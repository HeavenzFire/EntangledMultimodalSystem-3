import unittest
from heavenzfire.avatar_rig import AvatarRig, Landmark, PoseFrame, RigConfig, RigInputError, to_event


class AvatarRigTests(unittest.TestCase):
    def test_maps_and_bounds_controls(self):
        out = AvatarRig().update(PoseFrame(1000, {"nose": Landmark(.2, -.2)}), now_ms=1000)
        self.assertEqual(set(out), {"landmark.nose.x", "landmark.nose.y", "landmark.nose.z"})
        self.assertTrue(all(0 <= value <= 1 for value in out.values()))

    def test_low_confidence_is_ignored(self):
        out = AvatarRig().update(PoseFrame(1000, {"nose": Landmark(0, 0, confidence=.2)}), now_ms=1000)
        self.assertEqual(out, {})

    def test_rejects_stale_and_future_frames(self):
        for frame, now in ((PoseFrame(1, {}), 3000), (PoseFrame(2000, {}), 1000)):
            with self.assertRaises(RigInputError):
                AvatarRig().update(frame, now_ms=now)

    def test_rejects_nonfinite_and_out_of_range_values(self):
        for point in (Landmark(float("nan"), 0), Landmark(3, 0), Landmark(0, 0, confidence=2)):
            with self.assertRaises(RigInputError):
                AvatarRig().update(PoseFrame(1000, {"nose": point}), now_ms=1000)

    def test_smoothing_and_delta_limit(self):
        rig = AvatarRig(RigConfig(smoothing=1, max_delta_per_frame=.1))
        first = rig.update(PoseFrame(1000, {"nose": Landmark(-1, -1)}), now_ms=1000)
        second = rig.update(PoseFrame(1010, {"nose": Landmark(1, 1)}), now_ms=1010)
        self.assertAlmostEqual(second["landmark.nose.x"] - first["landmark.nose.x"], .1)

    def test_event_omits_raw_landmarks(self):
        frame = PoseFrame(1000, {"nose": Landmark(0, 0)}, "remote")
        event = to_event(frame, {"head.pitch": .2}, event_id="evt-1")
        self.assertEqual(event["schema"], "heavenzfire.event.v1")
        self.assertFalse(event["payload"]["raw_media_included"])
        self.assertNotIn("landmarks", event["payload"])

    def test_reset_clears_temporal_state(self):
        rig = AvatarRig()
        rig.update(PoseFrame(1000, {"nose": Landmark(-1, -1)}), now_ms=1000)
        rig.reset()
        out = rig.update(PoseFrame(1010, {"nose": Landmark(1, 1)}), now_ms=1010)
        self.assertEqual(out["landmark.nose.x"], 1)


if __name__ == "__main__":
    unittest.main()
