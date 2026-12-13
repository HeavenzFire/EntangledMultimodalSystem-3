"""HeavenzFire Music Room: local-first catalog, queue, rights and spatial audio primitives.

The core uses only Python's standard library. Optional playback requires soundfile
and sounddevice (install with: pip install soundfile sounddevice).
No network access, telemetry, remote media resolution, or file copying is performed.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Protocol, Sequence

SUPPORTED_AUDIO = frozenset({".mp3", ".flac", ".wav", ".ogg", ".opus", ".m4a", ".aac", ".aiff", ".aif"})
RIGHTS = frozenset({"unknown", "personal_copy", "licensed", "public_domain", "prohibited"})


class MusicRoomError(Exception):
    """Base exception for Music Room errors."""


class RightsError(MusicRoomError):
    """Raised when an operation is not authorized by the recorded rights state."""


class TrackNotFound(MusicRoomError):
    """Raised when a catalog track is absent or its source file is unavailable."""


@dataclass(frozen=True)
class Track:
    track_id: str
    path: str
    title: str
    artist: str
    album: str
    duration_seconds: float | None
    sha256: str
    size_bytes: int
    mtime_ns: int
    rights_status: str
    provenance: str
    added_at: float


@dataclass(frozen=True)
class Seat:
    """Listener position in a stereo listening room.

    azimuth_degrees: -90 is hard left, 0 is center, +90 is hard right.
    distance_meters: positive distance; attenuation is intentionally conservative.
    """
    name: str = "reference"
    azimuth_degrees: float = 0.0
    distance_meters: float = 1.0

    def validate(self) -> None:
        if not -90.0 <= self.azimuth_degrees <= 90.0:
            raise ValueError("azimuth_degrees must be between -90 and 90")
        if not 0.25 <= self.distance_meters <= 20.0:
            raise ValueError("distance_meters must be between 0.25 and 20")


class PlaybackBackend(Protocol):
    def play(self, path: str, seat: Seat) -> None: ...
    def pause(self) -> None: ...
    def resume(self) -> None: ...
    def stop(self) -> None: ...


def _sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _basic_metadata(path: Path) -> tuple[str, str, str, float | None]:
    """Read tags with mutagen when installed; degrade cleanly to filename metadata."""
    title, artist, album, duration = path.stem, "Unknown Artist", "Unknown Album", None
    try:
        from mutagen import File as MutagenFile  # optional dependency
        audio = MutagenFile(path, easy=True)
        if audio is not None:
            title = str((audio.get("title") or [title])[0])
            artist = str((audio.get("artist") or [artist])[0])
            album = str((audio.get("album") or [album])[0])
            if getattr(audio, "info", None) is not None:
                length = getattr(audio.info, "length", None)
                duration = float(length) if length is not None else None
    except ImportError:
        pass
    except Exception:
        # A malformed tag must not prevent a local file from being cataloged.
        pass
    return title, artist, album, duration


def render_spatial_stereo(samples: Sequence[float] | Sequence[Sequence[float]], seat: Seat
                          ) -> list[tuple[float, float]]:
    """Pan mono/stereo samples to a seat using equal-power gains and distance attenuation.

    Input samples are normalized floats. Stereo input is downmixed to mono before
    placement; this is a deliberate point-source model, not binaural/HRTF rendering.
    """
    seat.validate()
    pan = (seat.azimuth_degrees + 90.0) / 180.0
    left_gain = math.cos(pan * math.pi / 2.0)
    right_gain = math.sin(pan * math.pi / 2.0)
    attenuation = min(1.0, 1.0 / seat.distance_meters)
    rendered = []
    for sample in samples:
        if isinstance(sample, (tuple, list)):
            if len(sample) != 2:
                raise ValueError("stereo frames must contain exactly two channels")
            mono = (float(sample[0]) + float(sample[1])) / 2.0
        else:
            mono = float(sample)
        rendered.append((mono * left_gain * attenuation,
                         mono * right_gain * attenuation))
    return rendered


class MusicRoom:
    """SQLite-backed local music catalog and listening-session coordinator."""

    def __init__(self, database: str | os.PathLike[str], backend: PlaybackBackend | None = None):
        self.database = str(database)
        Path(self.database).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self.backend = backend
        self._lock = threading.RLock()
        self._queue: list[str] = []
        self._queue_index = 0
        self._state = "stopped"
        self._current_track: str | None = None
        self._seat = Seat()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA journal_mode=WAL")
        return db

    def _initialize(self) -> None:
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS tracks (
                    track_id TEXT PRIMARY KEY, path TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL, artist TEXT NOT NULL, album TEXT NOT NULL,
                    duration_seconds REAL, sha256 TEXT NOT NULL, size_bytes INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL, rights_status TEXT NOT NULL
                        CHECK(rights_status IN ('unknown','personal_copy','licensed','public_domain','prohibited')),
                    provenance TEXT NOT NULL, added_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_tracks_hash ON tracks(sha256);
                CREATE INDEX IF NOT EXISTS idx_tracks_artist ON tracks(artist);
                CREATE TABLE IF NOT EXISTS playlists (
                    playlist_id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS playlist_tracks (
                    playlist_id TEXT NOT NULL REFERENCES playlists(playlist_id) ON DELETE CASCADE,
                    position INTEGER NOT NULL, track_id TEXT NOT NULL REFERENCES tracks(track_id) ON DELETE CASCADE,
                    PRIMARY KEY(playlist_id, position)
                );
            """)

    @staticmethod
    def _track(row: sqlite3.Row) -> Track:
        return Track(**dict(row))

    def scan(self, roots: Iterable[str | os.PathLike[str]]) -> dict[str, int]:
        """Index supported files in-place. Symlinks are skipped; files are never copied."""
        discovered = indexed = unchanged = errors = 0
        for raw_root in roots:
            root = Path(raw_root).expanduser().resolve(strict=True)
            if not root.is_dir():
                raise ValueError(f"Library root is not a directory: {root}")
            for directory, dirnames, filenames in os.walk(root, followlinks=False):
                dirnames[:] = [d for d in dirnames if not (Path(directory) / d).is_symlink()]
                for filename in filenames:
                    path = Path(directory) / filename
                    if path.suffix.lower() not in SUPPORTED_AUDIO or path.is_symlink():
                        continue
                    discovered += 1
                    try:
                        resolved = path.resolve(strict=True)
                        if not resolved.is_file() or not resolved.is_relative_to(root):
                            errors += 1
                            continue
                        stat = resolved.stat()
                        with self._connect() as db:
                            prior = db.execute("SELECT * FROM tracks WHERE path=?", (str(resolved),)).fetchone()
                        if prior and prior["size_bytes"] == stat.st_size and prior["mtime_ns"] == stat.st_mtime_ns:
                            unchanged += 1
                            continue
                        digest = _sha256(resolved)
                        title, artist, album, duration = _basic_metadata(resolved)
                        now = time.time()
                        track_id = prior["track_id"] if prior else str(uuid.uuid4())
                        with self._connect() as db:
                            db.execute("""
                                INSERT INTO tracks VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
                                ON CONFLICT(path) DO UPDATE SET
                                title=excluded.title, artist=excluded.artist, album=excluded.album,
                                duration_seconds=excluded.duration_seconds, sha256=excluded.sha256,
                                size_bytes=excluded.size_bytes, mtime_ns=excluded.mtime_ns
                            """, (track_id, str(resolved), title, artist, album, duration, digest,
                                  stat.st_size, stat.st_mtime_ns,
                                  prior["rights_status"] if prior else "unknown",
                                  "indexed_from_local_library", prior["added_at"] if prior else now))
                        indexed += 1
                    except (OSError, sqlite3.Error):
                        errors += 1
        return {"discovered": discovered, "indexed_or_updated": indexed,
                "unchanged": unchanged, "errors": errors}

    def list_tracks(self, query: str | None = None) -> list[Track]:
        with self._connect() as db:
            if query:
                needle = f"%{query}%"
                rows = db.execute("""SELECT * FROM tracks WHERE title LIKE ? OR artist LIKE ?
                                     OR album LIKE ? ORDER BY artist,title""",
                                  (needle, needle, needle)).fetchall()
            else:
                rows = db.execute("SELECT * FROM tracks ORDER BY artist,title").fetchall()
        return [self._track(row) for row in rows]

    def get_track(self, track_id: str) -> Track:
        with self._connect() as db:
            row = db.execute("SELECT * FROM tracks WHERE track_id=?", (track_id,)).fetchone()
        if row is None:
            raise TrackNotFound(track_id)
        return self._track(row)

    def set_rights(self, track_id: str, status: str) -> Track:
        if status not in RIGHTS:
            raise ValueError(f"rights status must be one of {sorted(RIGHTS)}")
        with self._connect() as db:
            result = db.execute("UPDATE tracks SET rights_status=? WHERE track_id=?",
                                (status, track_id))
            if result.rowcount != 1:
                raise TrackNotFound(track_id)
        return self.get_track(track_id)

    def assert_playable(self, track_id: str) -> Track:
        track = self.get_track(track_id)
        if track.rights_status == "prohibited":
            raise RightsError("Playback blocked: this track is marked prohibited")
        if not Path(track.path).is_file():
            raise TrackNotFound(f"Local source is unavailable: {track.path}")
        return track

    def assert_distributable(self, track_id: str) -> Track:
        track = self.get_track(track_id)
        if track.rights_status not in {"licensed", "public_domain"}:
            raise RightsError("Distribution blocked: explicit licensed/public-domain status required")
        raise RightsError("Distribution is not implemented; Music Room is a local listening library")

    def create_playlist(self, name: str) -> str:
        clean = name.strip()
        if not clean:
            raise ValueError("playlist name cannot be empty")
        playlist_id = str(uuid.uuid4())
        with self._connect() as db:
            db.execute("INSERT INTO playlists VALUES(?,?,?)", (playlist_id, clean, time.time()))
        return playlist_id

    def add_to_playlist(self, playlist_id: str, track_id: str) -> None:
        self.get_track(track_id)
        with self._connect() as db:
            exists = db.execute("SELECT 1 FROM playlists WHERE playlist_id=?", (playlist_id,)).fetchone()
            if not exists:
                raise MusicRoomError(f"Unknown playlist: {playlist_id}")
            position = db.execute("SELECT COALESCE(MAX(position),-1)+1 FROM playlist_tracks WHERE playlist_id=?",
                                  (playlist_id,)).fetchone()[0]
            db.execute("INSERT INTO playlist_tracks VALUES(?,?,?)", (playlist_id, position, track_id))

    def playlist(self, playlist_id: str) -> list[Track]:
        with self._connect() as db:
            rows = db.execute("""SELECT t.* FROM playlist_tracks p JOIN tracks t USING(track_id)
                                 WHERE p.playlist_id=? ORDER BY p.position""", (playlist_id,)).fetchall()
        return [self._track(row) for row in rows]

    def load_queue(self, track_ids: Sequence[str], start_at: int = 0) -> None:
        if not track_ids:
            raise ValueError("queue must contain at least one track")
        if not 0 <= start_at < len(track_ids):
            raise ValueError("start_at is outside the queue")
        for track_id in track_ids:
            self.assert_playable(track_id)
        with self._lock:
            self._queue = list(track_ids)
            self._queue_index = start_at
            self._current_track = None
            self._state = "stopped"

    def set_seat(self, seat: Seat) -> None:
        seat.validate()
        with self._lock:
            self._seat = seat

    def play(self) -> Track:
        with self._lock:
            if not self._queue:
                raise MusicRoomError("Playback queue is empty")
            track = self.assert_playable(self._queue[self._queue_index])
            if self.backend is None:
                raise MusicRoomError("No playback backend configured; install the optional audio extra")
            self.backend.play(track.path, self._seat)
            self._current_track, self._state = track.track_id, "playing"
            return track

    def pause(self) -> None:
        with self._lock:
            if self._state != "playing" or self.backend is None:
                raise MusicRoomError("Cannot pause: playback is not active")
            self.backend.pause()
            self._state = "paused"

    def resume(self) -> None:
        with self._lock:
            if self._state != "paused" or self.backend is None:
                raise MusicRoomError("Cannot resume: playback is not paused")
            self.backend.resume()
            self._state = "playing"

    def stop(self) -> None:
        with self._lock:
            if self.backend is not None and self._state != "stopped":
                self.backend.stop()
            self._state, self._current_track = "stopped", None

    def next(self) -> Track:
        with self._lock:
            if not self._queue or self._queue_index + 1 >= len(self._queue):
                raise MusicRoomError("Already at the end of the queue")
            self._queue_index += 1
        return self.play()

    def session_state(self) -> dict:
        with self._lock:
            return {"state": self._state, "current_track": self._current_track,
                    "queue": list(self._queue), "queue_index": self._queue_index,
                    "seat": asdict(self._seat)}


class SoundDeviceBackend:
    """Optional file playback backend. Audio is decoded locally; no streaming service."""
    def __init__(self):
        try:
            import sounddevice as sd
            import soundfile as sf
        except ImportError as exc:
            raise RuntimeError("Install optional dependencies: pip install sounddevice soundfile") from exc
        self._sd, self._sf = sd, sf
        self._stream = None
        self._file = None
        self._seat = Seat()
        self._lock = threading.RLock()

    def play(self, path: str, seat: Seat) -> None:
        self.stop()
        self._file = self._sf.SoundFile(path)
        self._seat = seat
        def callback(outdata, frames, _time_info, status):
            if status:
                pass  # Device status is intentionally not sent anywhere.
            data = self._file.read(frames, dtype="float32", always_2d=True)
            if len(data) == 0:
                raise self._sd.CallbackStop
            mono = data.mean(axis=1)
            pan = (seat.azimuth_degrees + 90.0) / 180.0
            left, right = math.cos(pan * math.pi / 2), math.sin(pan * math.pi / 2)
            gain = min(1.0, 1.0 / seat.distance_meters)
            outdata[:len(data), 0] = mono * left * gain
            outdata[:len(data), 1] = mono * right * gain
            if len(data) < frames:
                outdata[len(data):] = 0
                raise self._sd.CallbackStop
        self._stream = self._sd.OutputStream(samplerate=self._file.samplerate,
                                             channels=2, dtype="float32", callback=callback)
        self._stream.start()

    def pause(self) -> None:
        if self._stream:
            self._stream.stop()

    def resume(self) -> None:
        if self._stream:
            self._stream.start()

    def stop(self) -> None:
        if self._stream:
            self._stream.close()
            self._stream = None
        if self._file:
            self._file.close()
            self._file = None
