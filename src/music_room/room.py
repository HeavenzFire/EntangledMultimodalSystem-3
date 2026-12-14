"""Privacy-first hybrid Music Room core.

The module coordinates playback adapters; it does not fetch media, record audio,
phone home, or collect analytics. Local and online adapters are supplied by the
host application. Online use is opt-in per room and never required for local play.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal, Protocol, Sequence
from uuid import uuid4

Mode = Literal["local", "online"]


class MusicRoomError(ValueError):
    """Raised when a requested room operation violates its safety contract."""


@dataclass(frozen=True)
class Track:
    """Opaque media reference. Avoid putting titles or personal data in events."""
    track_id: str
    source: Mode
    uri: str

    def __post_init__(self) -> None:
        if not self.track_id.strip() or not self.uri.strip():
            raise MusicRoomError("track_id and uri are required")
        if self.source not in ("local", "online"):
            raise MusicRoomError("source must be local or online")
        if self.source == "online" and not self.uri.lower().startswith(("https://", "http://")):
            raise MusicRoomError("online tracks require an HTTP(S) URI")
        if self.source == "local" and self.uri.lower().startswith(("http://", "https://")):
            raise MusicRoomError("local tracks must use a local adapter URI")


class PlaybackAdapter(Protocol):
    def play(self, track: Track) -> None: ...
    def pause(self) -> None: ...
    def stop(self) -> None: ...
    def set_volume(self, volume: float) -> None: ...


class EventSink(Protocol):
    def publish(self, event: dict) -> None: ...


class MusicRoom:
    """A small deterministic controller for local and explicitly enabled online play."""
    EVENT_TYPE = "heavenzfire.music_room.state.v1"
    LEDGER_SCHEMA = "heavenzfire.event.v1"

    def __init__(self, local: PlaybackAdapter, online: PlaybackAdapter,
                 event_sink: EventSink | None = None, *, online_enabled: bool = False,
                 recording_enabled: bool = False) -> None:
        self._adapters = {"local": local, "online": online}
        self._event_sink = event_sink
        self._online_enabled = bool(online_enabled)
        # Recording is intentionally unsupported by this core; opt-in alone is not enough.
        if recording_enabled:
            raise MusicRoomError("recording is not implemented; use a separately audited consent workflow")
        self._queue: list[Track] = []
        self._current: Track | None = None
        self._paused = False
        self._volume = 0.7
        self._active_mode: Mode | None = None

    @property
    def queue(self) -> tuple[Track, ...]:
        return tuple(self._queue)

    @property
    def current(self) -> Track | None:
        return self._current

    @property
    def volume(self) -> float:
        return self._volume

    @property
    def online_enabled(self) -> bool:
        return self._online_enabled

    def set_online_enabled(self, enabled: bool) -> None:
        self._online_enabled = bool(enabled)
        if not self._online_enabled and self._current is not None and self._active_mode == "online":
            self._adapters["online"].stop()
            self._current = None
            self._active_mode = None
            self._paused = False
            self._emit("playback_stopped", mode="online")
        self._emit("online_access_enabled" if enabled else "online_access_disabled")

    def enqueue(self, track: Track) -> None:
        if track.source == "online" and not self._online_enabled:
            raise MusicRoomError("online playback is disabled; enable it explicitly first")
        self._queue.append(track)
        self._emit("track_queued")

    def play_next(self) -> Track:
        if not self._queue:
            raise MusicRoomError("queue is empty")
        track = self._queue[0]
        if track.source == "online" and not self._online_enabled:
            raise MusicRoomError("online playback was disabled before playback")
        if self._current is not None:
            self._adapters[self._active_mode].stop()  # type: ignore[index]
        self._adapters[track.source].play(track)
        self._queue.pop(0)
        self._current = track
        self._active_mode = track.source
        self._paused = False
        self._emit("playback_started", mode=track.source)
        return track

    def pause(self) -> None:
        if self._current is None or self._paused:
            return
        self._adapters[self._active_mode].pause()  # type: ignore[index]
        self._paused = True
        self._emit("playback_paused")

    def resume(self) -> None:
        if self._current is None or not self._paused:
            return
        self._adapters[self._active_mode].play(self._current)  # type: ignore[index]
        self._paused = False
        self._emit("playback_resumed")

    def stop(self) -> None:
        if self._current is None:
            return
        self._adapters[self._active_mode].stop()  # type: ignore[index]
        self._current = None
        self._active_mode = None
        self._paused = False
        self._emit("playback_stopped")

    def clear_queue(self) -> None:
        self._queue.clear()
        self._emit("queue_cleared")

    def set_volume(self, volume: float) -> None:
        if isinstance(volume, bool) or not isinstance(volume, (int, float)) or not 0.0 <= volume <= 1.0:
            raise MusicRoomError("volume must be a number from 0.0 to 1.0")
        self._volume = float(volume)
        # Apply only to adapters currently in use; adapters define their own output routing.
        for adapter in self._adapters.values():
            adapter.set_volume(self._volume)
        self._emit("volume_changed")

    def _emit(self, action: str, *, mode: Mode | None = None) -> None:
        if self._event_sink is None:
            return
        # No track URI/title, user identity, device data, or listening analytics enter the ledger.
        event = {
            "schema": self.LEDGER_SCHEMA,
            "event_id": str(uuid4()),
            "event_type": self.EVENT_TYPE,
            "occurred_at": datetime.now(timezone.utc).isoformat(),
            "producer": "uf-15-music-room",
            "aggregate_id": "music-room",
            "payload": {"action": action, "mode": mode},
        }
        self._event_sink.publish(event)
