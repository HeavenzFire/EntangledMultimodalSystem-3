# UF-05 — Webcam Eyes

## Scope
src/vision/webcam_eyes.py provides a consent-gated local camera source. It acquires frames for caller-owned vision processing; it does not implement face recognition, identity inference, recording, streaming, or remote upload.

## Privacy and safety invariants
- Camera access requires explicit consent_granted=True and an explicit start() call.
- OpenCV is optional and imported only when the default capture backend is used.
- Frames are returned only to the caller in process memory; no image bytes are written or sent to the event sink.
- heavenzfire.event.v1 lifecycle events contain only camera index, requested dimensions, and frame counts.
- stop() releases the device and is idempotent. No camera opens at import time.

## Install and use
Install the optional dependency: `python -m pip install opencv-python`.
```python
from src.vision.webcam_eyes import WebcamConfig, WebcamEyes
with WebcamEyes(WebcamConfig(0, 640, 480), consent_granted=True) as eyes:
    ok, frame = eyes.read()  # process locally; never publish frame bytes
```

A compatible custom backend can be injected using capture_factory. It must implement isOpened(), set(), read(), and release().

## Tests
Run `python -m unittest tests.test_webcam_eyes -v`. Tests use a fake camera and do not require hardware or OpenCV. Passing unit tests do not prove a physical camera works on a particular host.