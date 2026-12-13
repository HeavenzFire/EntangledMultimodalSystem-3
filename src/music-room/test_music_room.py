"""Adversarial and behavioral tests for the Music Room core (stdlib only)."""
import tempfile
import unittest
import wave
from pathlib import Path

from music_room import MusicRoom, RightsError, Seat, MusicRoomError, TrackNotFound, render_spatial_stereo


class FakeBackend:
    def __init__(self):
        self.events = []
    def play(self, path, seat): self.events.append(("play", path, seat.name))
    def pause(self): self.events.append(("pause",))
    def resume(self): self.events.append(("resume",))
    def stop(self): self.events.append(("stop",))


class MusicRoomTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "library"
        self.root.mkdir()
        self.db = Path(self.tmp.name) / "catalog.sqlite"
        self.backend = FakeBackend()
        self.room = MusicRoom(self.db, self.backend)
        self.track_path = self.root / "tone.wav"
        with wave.open(str(self.track_path), "wb") as out:
            out.setnchannels(1); out.setsampwidth(2); out.setframerate(8000)
            out.writeframes(b"\x00\x00" * 800)
        self.room.scan([self.root])
        self.track = self.room.list_tracks()[0]

    def tearDown(self):
        self.tmp.cleanup()

    def test_scan_is_idempotent_and_hashes_source(self):
        first = self.room.scan([self.root])
        second = self.room.scan([self.root])
        self.assertEqual(first["indexed_or_updated"], 0)
        self.assertEqual(second["unchanged"], 1)
        self.assertEqual(len(self.track.sha256), 64)
        self.assertEqual(self.track.rights_status, "unknown")

    def test_playlist_persists_and_preserves_order(self):
        playlist_id = self.room.create_playlist("Evening")
        self.room.add_to_playlist(playlist_id, self.track.track_id)
        self.assertEqual([x.track_id for x in self.room.playlist(playlist_id)],
                         [self.track.track_id])

    def test_distribution_never_enabled_by_metadata_flag(self):
        self.room.set_rights(self.track.track_id, "licensed")
        with self.assertRaises(RightsError):
            self.room.assert_distributable(self.track.track_id)

    def test_prohibited_track_cannot_be_queued_or_played(self):
        self.room.set_rights(self.track.track_id, "prohibited")
        with self.assertRaises(RightsError):
            self.room.load_queue([self.track.track_id])

    def test_queue_state_machine_and_seat(self):
        self.room.load_queue([self.track.track_id])
        seat = Seat("balcony", 25, 2)
        self.room.set_seat(seat)
        self.room.play()
        self.assertEqual(self.room.session_state()["state"], "playing")
        self.room.pause(); self.room.resume(); self.room.stop()
        self.assertEqual([e[0] for e in self.backend.events],
                         ["play", "pause", "resume", "stop"])

    def test_queue_rejects_invalid_transition(self):
        with self.assertRaises(MusicRoomError):
            self.room.pause()

    def test_spatial_equal_power_and_distance(self):
        center = render_spatial_stereo([1.0], Seat())[0]
        left = render_spatial_stereo([1.0], Seat(azimuth_degrees=-90))[0]
        farther = render_spatial_stereo([1.0], Seat(distance_meters=2))[0]
        self.assertAlmostEqual(center[0], center[1], places=7)
        self.assertAlmostEqual(left[1], 0.0, places=7)
        self.assertAlmostEqual(farther[0], center[0] / 2, places=7)

    def test_seat_bounds_are_enforced(self):
        with self.assertRaises(ValueError):
            self.room.set_seat(Seat(azimuth_degrees=91))

    def test_missing_source_blocks_playback(self):
        self.track_path.unlink()
        self.room.load_queue([self.track.track_id])
        with self.assertRaises(TrackNotFound):
            self.room.play()


if __name__ == "__main__":
    unittest.main()
