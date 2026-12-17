import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sophia_environment import (
    AudioEvent, EnvironmentError, PerceptionConsent, RoomPresence,
    RoomSpec, SensorKind, SophiaRoom,
)


class SophiaRoomTests(unittest.TestCase):
    def test_room_has_bed_and_webcam_display(self):
        room = RoomSpec()
        kinds = {obj.kind for obj in room.objects}
        ids = {obj.object_id for obj in room.objects}
        self.assertIn("bed", kinds)
        self.assertIn("webcam-screen", ids)

    def test_presence_moves_in_room(self):
        presence = RoomPresence()
        pos = presence.move(1.0, -2.0, RoomSpec())
        self.assertEqual(pos, (1.0, 0.0, -0.2))

    def test_presence_clamped_to_room_bounds(self):
        presence = RoomPresence()
        x, _, z = presence.move(1000.0, -1000.0, RoomSpec())
        self.assertLessEqual(x, 3.65)
        self.assertGreaterEqual(z, -3.15)

    def test_non_finite_movement_rejected(self):
        with self.assertRaises(EnvironmentError):
            RoomPresence().move(float("nan"), 0.0, RoomSpec())

    def test_turn_wraps(self):
        presence = RoomPresence(yaw_degrees=350.0)
        self.assertEqual(presence.turn(20.0), 10.0)

    def test_camera_off_by_default(self):
        room = SophiaRoom()
        self.assertFalse(room.camera_available())
        self.assertFalse(room.handshake()["privacy"]["camera_enabled"])

    def test_microphone_event_requires_consent(self):
        with self.assertRaises(EnvironmentError):
            SophiaRoom().ingest_audio_event(AudioEvent.MUSIC_LIKE, 0.8)

    def test_opt_in_audio_event_is_local_and_sequenced(self):
        room = SophiaRoom(consent=PerceptionConsent(microphone_enabled=True))
        event = room.ingest_audio_event(AudioEvent.LAUGHTER_LIKE, 0.72)
        self.assertEqual(event.kind, SensorKind.MICROPHONE)
        self.assertEqual(event.source, "local-adapter")
        self.assertEqual(room.event_sequence, 1)

    def test_bad_confidence_rejected(self):
        room = SophiaRoom(consent=PerceptionConsent(microphone_enabled=True))
        with self.assertRaises(EnvironmentError):
            room.ingest_audio_event(AudioEvent.SPEECH, 1.5)

    def test_no_persistence_or_network_egress(self):
        for kwargs in ({"persist_media": True}, {"network_egress": True}):
            with self.assertRaises(EnvironmentError):
                PerceptionConsent(**kwargs)

    def test_room_and_body_protocols_are_linked(self):
        packet = SophiaRoom().handshake()
        self.assertEqual(packet["protocol"], "heavenzfire.sophia.room.v1")
        self.assertEqual(packet["body_protocol"], "heavenzfire.avatar.rig.v1")
        self.assertIn("room.navigation", packet["capabilities"])

    def test_side_by_side_presence_is_separate_and_consent_gated(self):
        packet = SophiaRoom().handshake()
        self.assertEqual(packet["participants"]["sophia"]["role"], "avatar")
        self.assertTrue(packet["participants"]["zach"]["consent_required"])
        self.assertFalse(packet["media_surfaces"][0]["remote_transport"])


if __name__ == "__main__":
    unittest.main()
