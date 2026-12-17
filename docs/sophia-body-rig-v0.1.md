# Sophia body-rig v0.1 — adapter contract

**Attribution:** Zachary Dakota Hulse — HeavenzFire Lab  
**Status:** deterministic local prototype; vendor integration not verified.

## Scope and safety

The rig defines a normalized avatar-local skeleton, pose targets and an explicit
gesture state machine. It emits visual joint rotations only. It does not model
or claim biological sensation, nerve activity, pain, pleasure, arousal, or
medical outcomes. No sexual/explicit behavior is represented. No autonomous
movement is scheduled.

## Canonical joint identifiers

`root`, `spine`, `neck`; bilateral chains `shoulder.L/R`,
`elbow.L/R`, `wrist.L/R`; optional wing chains `wing_root.L/R`,
`wing_tip.L/R`. Parent relationships are defined in
`src/sophia_body_rig.py`. Positions are normalized local-space coordinates.
The host avatar's skeleton must map these stable IDs to its own bone names.

## Pose/state API

- `neutral_pose()` — arms and optional wings at neutral rotation.
- `arm_raise(side, degrees)` — target shoulder, elbow and wrist; side is
  `L|R`, requested shoulder sweep is 0–120 degrees.
- `gesture_pose(Gesture, side)` — `idle`, `arm_raise`, `wave`, `point`,
  `open_arms`, `rest`.
- `GestureController.transition(state, side)` — validates allowed transitions,
  increments a monotonic sequence, and returns a pose. No interpolation is
  implied; the renderer owns easing and frame timing.

## Muse / Chrome extension handshake (proposal; no live platform access claimed)

Transport: extension content script ↔ self-hosted local companion bridge.
Default-deny egress. Bind only to loopback; no cloud relay, telemetry, analytics,
remote fonts, or external asset fetches. A deployment must explicitly configure
its own origin allowlist and local port. Do not embed credentials in messages.

Envelope (JSON):

```json
{
  "protocol": "heavenzfire.avatar.rig.v1",
  "type": "pose.command",
  "session": "ephemeral-session-id",
  "sequence": 1,
  "request_id": "opaque-random-id",
  "issued_at_ms": 1797379200000,
  "expires_at_ms": 1797379201500,
  "pose": {
    "name": "arm_raise",
    "targets": [
      {"joint": "shoulder.R", "rotation_deg": [0, 0, -110]},
      {"joint": "elbow.R", "rotation_deg": [18, 0, 0]},
      {"joint": "wrist.R", "rotation_deg": [0, 0, 0]}
    ]
  }
}
```

Reply envelope: same `protocol`, `type: pose.ack|pose.reject`, matching
`session`, `sequence`, `request_id`, and a bounded `reason` on rejection.
Receivers MUST reject unknown protocol versions/types/joints, expired commands,
replayed or non-increasing sequence numbers, non-finite values, out-of-range
rotations, and commands from unapproved origins. Require an explicit local
user gesture to enable a session; provide immediate stop/revoke. A disconnect,
timeout, tab change, or visibility loss returns the renderer to neutral.
Never interpret text content as executable code.

## Renderer adapter requirements

1. Negotiate protocol/version and exact bone-map capability before motion.
2. Map normalized Euler targets to host local bone axes; confirm handedness,
   rest pose, units, quaternion convention, and wing availability.
3. Apply clamped, rate-limited interpolation in the renderer, not the bridge.
4. Acknowledge only after the host accepted the target; distinguish accepted,
   rendered, and completed states.
5. Keep lip-sync and facial animation channels independent from arm/wing channels.

## What this proves / does not prove

This prototype proves a local deterministic joint vocabulary, pose construction,
transition validation, and a message contract an adapter can implement. It
does not prove that Muse exposes armature/bone controls, that a Chrome extension
can access the avatar renderer, or that Meta permits external pose injection.
Those require platform documentation, authorized integration access, a real
avatar skeleton/bone map, and an end-to-end test in the target runtime.
## Renderer adapter implementation step — 2026-12-16

`src/sophia_renderer_adapter.py` now implements a fail-closed local command validator and `RendererAdapter` / `RendererCapabilities` protocol. It requires trusted actual-origin metadata from the host, exact approved-origin match, active consent and established session ID, increasing sequence, bounded command TTL, known canonical joint IDs, unique targets, finite values within canonical joint limits, and explicit renderer units/handedness/axis convention.

The adapter also validates host bone-map completeness and uniqueness. It does not instantiate a 3D engine, perform interpolation, or claim the host has a renderer hook. A real adapter must implement `capabilities()` and `apply_pose()` and must report accepted/rendered/completed as distinct states.

Dependency-free tests: `tests/test_sophia_renderer_adapter.py`; workflow: `.github/workflows/sophia-renderer-adapter-tests.yml`. The repository-wide CI failures observed on this PR are separately blocked by existing dependency setup (PyAudio wheel build, unavailable `unittest-mock`, missing NumPy in Windows test job, and lint parse errors); the new isolated standard-library workflow is intended to report this adapter contract independently.

**Integration boundary:** the renderer contract now matches the handshake PR's established session ID and exact-origin model, but no live extension-to-renderer transport, Muse/Meta armature access, actual host bone map, or rendered animation is implemented.
### Isolated renderer contract test result

- Workflow run: [49910392019](https://github.com/HeavenzFire/EntangledMultimodalSystem-3/actions/runs/49910392019), exact tested head `77b637471f105f3e843db2c188c06e729c7e5cd8`.
- Body rig: **10 tests passed, 0 failed**.
- Renderer adapter: **9 tests passed, 0 failed**.
- Combined: **19 tests passed, 0 failed** in the isolated dependency-free workflow, including exact expiry boundary, trusted-origin/session/consent checks, sequence monotonicity, joint limits and bone-map completeness.
- The broader repository CI still has independent environment/dependency failures; the isolated tests do not claim full repository green.