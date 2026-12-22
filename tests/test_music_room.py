import unittest
from src.music_room import MusicRoom, MusicRoomError, Track


class Adapter:
    def __init__(self): self.calls = []
    def play(self, track): self.calls.append(("play", track.track_id))
    def pause(self): self.calls.append(("pause",))
    def stop(self): self.calls.append(("stop",))
    def set_volume(self, volume): self.calls.append(("volume", volume))


class Sink:
    def __init__(self): self.events = []
    def publish(self, event): self.events.append(event)


class MusicRoomTests(unittest.TestCase):
    def setUp(self):
        self.local, self.online, self.sink = Adapter(), Adapter(), Sink()
        self.room = MusicRoom(self.local, self.online, self.sink)

    def test_local_playback_works_without_network_permission(self):
        track = Track("local-1", "local", "file:///music/song.ogg")
        self.room.enqueue(track)
        self.assertEqual(self.room.play_next(), track)
        self.assertIn(("play", "local-1"), self.local.calls)
        self.assertFalse(self.room.online_enabled)

    def test_online_requires_explicit_enable_at_enqueue_and_play(self):
        track = Track("remote-1", "online", "https://media.example/song.ogg")
        with self.assertRaises(MusicRoomError): self.room.enqueue(track)
        self.room.set_online_enabled(True)
        self.room.enqueue(track)
        self.room.set_online_enabled(False)
        with self.assertRaises(MusicRoomError): self.room.play_next()

    def test_hybrid_switch_stops_previous_adapter(self):
        local = Track("l", "local", "file:///l.ogg")
        remote = Track("r", "online", "https://media.example/r.ogg")
        self.room.enqueue(local); self.room.play_next()
        self.room.set_online_enabled(True); self.room.enqueue(remote); self.room.play_next()
        self.assertIn(("stop",), self.local.calls)
        self.assertIn(("play", "r"), self.online.calls)

    def test_revoking_online_access_stops_active_remote_playback(self):
        self.room.set_online_enabled(True)
        self.room.enqueue(Track("r", "online", "https://media.example/r.ogg"))
        self.room.play_next()
        self.room.set_online_enabled(False)
        self.assertIsNone(self.room.current)
        self.assertIn(("stop",), self.online.calls)

    def test_pause_resume_stop_and_clear(self):
        self.room.enqueue(Track("l", "local", "file:///l.ogg"))
        self.room.play_next(); self.room.pause(); self.room.resume(); self.room.stop()
        self.room.clear_queue()
        self.assertIsNone(self.room.current)
        self.assertEqual(self.room.queue, ())

    def test_volume_is_bounded_and_boolean_rejected(self):
        for value in (-0.1, 1.1, True, "0.5"):
            with self.assertRaises(MusicRoomError): self.room.set_volume(value)
        self.room.set_volume(0.25)
        self.assertEqual(self.room.volume, 0.25)

    def test_recording_is_not_implicitly_available(self):
        with self.assertRaises(MusicRoomError): MusicRoom(self.local, self.online, recording_enabled=True)

    def test_ledger_events_are_versioned_and_minimal(self):
        self.room.enqueue(Track("private-track-id", "local", "file:///private/title.ogg"))
        event = self.sink.events[-1]
        self.assertEqual(event["schema"], "heavenzfire.event.v1")
        self.assertEqual(event["event_type"], "heavenzfire.music_room.state.v1")
        self.assertEqual(event["payload"]["action"], "track_queued")
        self.assertNotIn("private-track-id", repr(event))
        self.assertNotIn("private/title", repr(event))

    def test_invalid_track_uris_rejected(self):
        with self.assertRaises(MusicRoomError): Track("x", "local", "https://example.com/x")
        with self.assertRaises(MusicRoomError): Track("x", "online", "file:///x")


if __name__ == "__main__": unittest.main()
