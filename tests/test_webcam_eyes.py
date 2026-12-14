import unittest
from src.vision.webcam_eyes import (
    CameraUnavailableError, ConsentRequiredError, FrameReadError,
    WebcamConfig, WebcamEyes, WebcamEyesError,
)
class FakeCapture:
    def __init__(self, opened=True, frames=None):
        self.opened, self.frames, self.released = opened, list(frames or [(True, object())]), False
    def isOpened(self): return self.opened
    def set(self, key, value): return True
    def read(self): return self.frames.pop(0) if self.frames else (False, None)
    def release(self): self.released = True

class WebcamEyesTests(unittest.TestCase):
    def test_consent_required_before_camera_factory(self):
        calls = []
        eyes = WebcamEyes(capture_factory=lambda index: calls.append(index))
        with self.assertRaises(ConsentRequiredError): eyes.start()
        self.assertEqual(calls, [])
    def test_start_read_stop_and_metadata_only_events(self):
        frame, capture, events = object(), FakeCapture(), []
        capture.frames = [(True, frame)]
        eyes = WebcamEyes(WebcamConfig(2, 320, 240), consent_granted=True,
                          capture_factory=lambda index: capture, event_sink=events.append)
        eyes.start()
        ok, result = eyes.read()
        self.assertTrue(ok); self.assertIs(result, frame)
        self.assertEqual(eyes.frames_read, 1)
        eyes.stop()
        self.assertTrue(capture.released); self.assertFalse(eyes.is_running)
        self.assertEqual([e["event_type"] for e in events], ["webcam.started", "webcam.stopped"])
        for event in events:
            self.assertEqual(event["schema"], "heavenzfire.event.v1")
            self.assertNotIn("frame", event["payload"]); self.assertNotIn("image", event["payload"])
        self.assertEqual(events[-1]["payload"]["frames_read"], 1)
    def test_failed_open_releases_device(self):
        capture, events = FakeCapture(opened=False), []
        eyes = WebcamEyes(consent_granted=True, capture_factory=lambda index: capture, event_sink=events.append)
        with self.assertRaises(CameraUnavailableError): eyes.start()
        self.assertTrue(capture.released); self.assertFalse(eyes.is_running)
        self.assertEqual(events[0]["event_type"], "webcam.unavailable")
    def test_read_failure_is_explicit(self):
        capture = FakeCapture(frames=[(False, None)])
        eyes = WebcamEyes(consent_granted=True, capture_factory=lambda index: capture)
        eyes.start()
        with self.assertRaises(FrameReadError): eyes.read()
        eyes.stop()
    def test_read_before_start_fails(self):
        eyes = WebcamEyes(consent_granted=True, capture_factory=lambda index: FakeCapture())
        with self.assertRaises(WebcamEyesError): eyes.read()
    def test_stop_is_idempotent(self):
        capture = FakeCapture()
        eyes = WebcamEyes(consent_granted=True, capture_factory=lambda index: capture)
        eyes.start(); eyes.stop(); eyes.stop()
        self.assertTrue(capture.released)
    def test_invalid_config_rejected(self):
        with self.assertRaises(ValueError): WebcamConfig(width=0)
        with self.assertRaises(ValueError): WebcamConfig(camera_index=-1)
if __name__ == "__main__": unittest.main()
