# HeavenzFire Music Room

Local-first listening room for a user's existing audio library. The core provides a SQLite catalog, SHA-256 source fingerprints, playlist persistence, a queue/state machine, provenance fields, rights gates, and a listener-seat stereo renderer.

## Design boundaries

- **No media hosting or distribution.** The library is indexed in place; source files are never copied, uploaded, or modified.
- **No network calls or telemetry.** Catalog and playback are local.
- **Rights are explicit.** New tracks start as `unknown`. `prohibited` blocks playback. Distribution authorization is deliberately not implemented, even for tracks marked licensed/public-domain.
- **Provenance is recorded.** Each track stores its absolute local source path, SHA-256, size, modification time, and indexing origin.
- **Optional metadata.** Install `mutagen` for richer tags. Without it, filename-derived title and neutral artist/album labels are used.
- **Optional audio output.** Install `soundfile` and `sounddevice` to use `SoundDeviceBackend`. The core and tests need only Python's standard library.

## Quick start

```python
from music_room import MusicRoom, SoundDeviceBackend, Seat

room = MusicRoom("./music-room.sqlite", backend=SoundDeviceBackend())
print(room.scan(["D:/Music"]))  # indexes supported files in place
tracks = room.list_tracks()
# Set rights only after checking the source and applicable license.
room.set_rights(tracks[0].track_id, "personal_copy")
room.load_queue([t.track_id for t in tracks])
room.set_seat(Seat(name="listening-chair", azimuth_degrees=0, distance_meters=1.2))
room.play()
```

Supported extensions: MP3, FLAC, WAV, OGG, OPUS, M4A, AAC, AIFF. Actual codec support depends on the local decoder/device stack.

## Verification

From this directory:

```bash
python -m unittest -v
```

Tests cover idempotent scanning, source hashing, persistent playlists, prohibited playback, the non-distribution boundary, queue transitions, spatial panning, distance attenuation, and missing source files.

## Spatial model limitations

The initial renderer uses equal-power stereo panning of a point source with conservative inverse-distance gain. Stereo input is downmixed to mono for positioning. It is not HRTF/binaural rendering, room impulse response convolution, head tracking, or calibrated speaker correction. Those require separately measured room/device profiles and dedicated DSP validation.

## Rights and provenance policy

A local file's presence does not establish ownership or a license. The default rights state is `unknown`; users must review rights before changing it. Personal listening and distribution are distinct permissions. No export, sharing, transcoding, ripping, or public streaming endpoint is provided.
