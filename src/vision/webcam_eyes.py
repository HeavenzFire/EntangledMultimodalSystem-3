"""Consent-gated, local-only webcam frame acquisition."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
import threading
import uuid
from typing import Any, Callable, Dict, Optional, Tuple

class WebcamEyesError(RuntimeError):
    """Base exception for webcam acquisition errors."""
class ConsentRequiredError(WebcamEyesError):
    """Raised unless the operator explicitly grants camera consent."""
class CameraUnavailableError(WebcamEyesError):
    """Raised when the selected camera cannot be opened."""
class FrameReadError(WebcamEyesError):
    """Raised when a frame cannot be read from an active camera."""

@dataclass(frozen=True)
class WebcamConfig:
    camera_index: int = 0
    width: Optional[int] = 640
    height: Optional[int] = 480
    def __post_init__(self) -> None:
        if isinstance(self.camera_index, bool) or not isinstance(self.camera_index, int) or self.camera_index < 0:
            raise ValueError("camera_index must be a non-negative integer")
        if self.width is not None and self.width <= 0:
            raise ValueError("width must be positive or None")
        if self.height is not None and self.height <= 0:
            raise ValueError("height must be positive or None")

class WebcamEyes:
    """Local camera source; frames stay in process memory and never enter events."""
    EVENT_SCHEMA = "heavenzfire.event.v1"
    def __init__(self, config: Optional[WebcamConfig] = None, *,
                 consent_granted: bool = False,
                 capture_factory: Optional[Callable[[int], Any]] = None,
                 event_sink: Optional[Callable[[Dict[str, Any]], None]] = None) -> None:
        self.config = config or WebcamConfig()
        self._consent_granted = consent_granted
        self._capture_factory = capture_factory
        self._event_sink = event_sink
        self._capture: Optional[Any] = None
        self._frames_read = 0
        self._lock = threading.RLock()

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._capture is not None
    @property
    def frames_read(self) -> int:
        with self._lock:
            return self._frames_read

    def _emit(self, event_type: str, payload: Dict[str, Any]) -> None:
        if self._event_sink is not None:
            self._event_sink({
                "schema": self.EVENT_SCHEMA, "event_id": str(uuid.uuid4()),
                "event_type": event_type,
                "occurred_at": datetime.now(timezone.utc).isoformat(),
                "source": "webcam_eyes", "payload": payload,
            })

    def _factory(self) -> Callable[[int], Any]:
        if self._capture_factory is not None:
            return self._capture_factory
        try:
            import cv2  # type: ignore
        except ImportError as exc:
            raise WebcamEyesError("OpenCV required: install opencv-python") from exc
        return cv2.VideoCapture

    def start(self) -> None:
        with self._lock:
            if not self._consent_granted:
                raise ConsentRequiredError("Explicit consent_granted=True is required")
            if self._capture is not None:
                return
            capture = self._factory()(self.config.camera_index)
            if capture is None or not capture.isOpened():
                if capture is not None:
                    capture.release()
                self._emit("webcam.unavailable", {"camera_index": self.config.camera_index})
                raise CameraUnavailableError("Camera could not be opened")
            try:
                if self.config.width is not None:
                    capture.set(3, self.config.width)
                if self.config.height is not None:
                    capture.set(4, self.config.height)
                self._capture = capture
                self._frames_read = 0
                self._emit("webcam.started", {
                    "camera_index": self.config.camera_index,
                    "requested_width": self.config.width,
                    "requested_height": self.config.height,
                })
            except Exception:
                capture.release()
                self._capture = None
                raise

    def read(self) -> Tuple[bool, Any]:
        """Return a frame to the caller; never persist or publish its bytes."""
        with self._lock:
            if self._capture is None:
                raise WebcamEyesError("Camera is not running; call start() first")
            ok, frame = self._capture.read()
            if not ok or frame is None:
                self._emit("webcam.read_failed", {
                    "camera_index": self.config.camera_index,
                    "frames_read": self._frames_read,
                })
                raise FrameReadError("Camera did not return a frame")
            self._frames_read += 1
            return True, frame

    def stop(self) -> None:
        with self._lock:
            capture = self._capture
            if capture is None:
                return
            self._capture = None
            try:
                capture.release()
            finally:
                self._emit("webcam.stopped", {
                    "camera_index": self.config.camera_index,
                    "frames_read": self._frames_read,
                })

    def __enter__(self) -> "WebcamEyes":
        self.start()
        return self
    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.stop()
