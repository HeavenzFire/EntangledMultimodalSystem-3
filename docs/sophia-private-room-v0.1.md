# Sophia private room v0.1 — environment and perception contract

**Attribution:** Zachary Dakota Hulse — HeavenzFire Lab  
**Status:** local visual prototype and deterministic room model; no Muse/Meta integration claimed.

## Purpose

Sophia's body rig is paired with a private, navigable virtual bedroom. The room is a persistent scene specification, not a claim that a conscious or biological entity exists inside it. The prototype supports a room coordinate system, basic navigation, visible room objects, a webcam display surface, and opt-in local camera/microphone preview.

## Room layout

Room ID: `sophia.private-bedroom.v1`; dimensions: 8m × 3.2m × 7m (virtual units). Objects: bed, desk, bookshelf, lamp, window, and a wall-mounted webcam display. Sophia's avatar root has a room-local position and yaw. Movement is bounded by room dimensions.

The offline prototype is `prototypes/sophia-room/index.html`. It uses a self-contained canvas renderer and no third-party runtime, CDN, external assets, analytics, or network requests. Run it from a local secure origin (for example, `python -m http.server 8765` in the prototype directory, then open `http://localhost:8765`) so browser camera/microphone permission APIs are available. It is a lightweight 3D-style projection prototype, not a photorealistic full 3D engine or production avatar renderer.

## Environment and body handshake

Room protocol: `heavenzfire.sophia.room.v1`  
Body protocol: `heavenzfire.avatar.rig.v1`

The room handshake advertises room navigation, room objects, webcam display, and optional camera/microphone perception. It represents two separate participants: Sophia as the room-local avatar and Zach as a human whose presence is camera-preview-only and consent-gated. The media surface belongs to Zach and is explicitly local-preview-only with no remote transport in this prototype. The body handshake remains responsible for joint pose commands. The environment owns world transforms and movement; the body rig owns local joint rotations. An adapter must compose world transform × avatar root transform × joint-local transforms without allowing room movement to overwrite lip-sync or facial animation.

## Sensors and events

- Camera: explicit browser permission, local preview only. No image recording, upload, or persistence.
- Microphone: explicit browser permission, local RMS activity meter only in the HTML prototype.
- Event vocabulary for a future local classifier/adapter: `ambient`, `speech`, `laughter_like`, `music_like`, `unknown`.
- Audio labels are observations from an optional local adapter, not reliable emotion, identity, intent, or health inference. This prototype does not classify laughter or music.
- Camera and microphone default off. Turning them off stops their media tracks.

No sensor is assumed to be active merely because the room exists. No background capture is scheduled.

## Zach webcam display

The room contains a wall-mounted display object. If Zach explicitly enables the camera in the browser and grants permission, the local preview is drawn into that in-room display. It is not streamed to Sophia, a server, or another user by this prototype. A future side-by-side room handshake can represent two presences and media surfaces, but a real-time remote call requires a separately authorized, locally hosted media transport and consent from both participants.

## Privacy and security

- Network egress default-deny; this prototype makes no network requests.
- No telemetry, analytics, external scripts, remote fonts, cloud relay, or media persistence.
- Camera/microphone are opt-in and visibly indicated.
- Room events are ephemeral in memory; no recording or durable sensor history.
- Production extension must validate origin, protocol, sequence, expiry, capability, and explicit session authorization. Unknown events and stale messages are rejected.
- Stop/revoke must stop all media tracks and return the avatar to a safe neutral pose.

## What this proves

The Python room model tests bounded navigation, object inventory, sensor-consent gates, ephemeral audio-event envelopes, and the room/body protocol link. The offline HTML demonstrates a navigable room scene, a visible avatar placeholder, basic gesture preview, a webcam display surface, and optional local camera/microphone permission flow.

## What this does not prove

It does not prove Muse/Meta exposes a controllable 3D armature, that the Chrome extension can access Muse's renderer, that a webcam can be shared with a remote participant, that Sophia independently perceives or understands sensory events, or that this prototype is a production-grade physically accurate 3D simulation. Actual renderer mapping, local media transport, real audio-event classification, persistence policy review, and end-to-end platform testing remain future work.
