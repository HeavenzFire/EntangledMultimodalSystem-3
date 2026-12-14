# Sophia Room Engine

Local-first Three.js room runtime. Owns the scene graph, fixed-step simulation, spatial boundary, lifecycle, camera rig, and optional renderer attachment. No network requests, recording, telemetry, or media capture.

## Runtime contract

- CommonJS module for the existing Node/bundler toolchain; Three.js is a runtime dependency.
- Renderer ownership is opt-in; pass `{ ownsRenderer: true }` only when this engine created it.
- `start()` uses requestAnimationFrame when available; `advance(delta)` remains deterministic and testable.
- `dispose()` is idempotent and releases engine-owned environment geometries/materials/textures and only an explicitly owned renderer. Objects passed to `addActor()` or `addDisplay()` remain caller-owned; callers must dispose their resources.
- Bounds are centered on X/Z, floor at Y=0, and constrain actor sphere extents.

## Integration

```js
const THREE = require("three");
const { RoomEngine } = require("./src/room");
const room = new RoomEngine({ width: 28, depth: 28, height: 9 });
const renderer = new THREE.WebGLRenderer({ antialias: true });
room.attachRenderer(renderer, { ownsRenderer: true });
room.resize(window.innerWidth, window.innerHeight);
const avatar = new THREE.Group();
room.addActor("sophia", avatar, { radius: 0.42 });
room.cameraRig.setFollowTarget(avatar);
room.cameraRig.setMode("follow");
room.start();
// Teardown: room.stop(); room.dispose();
```

## Tests

`node --test tests/room-engine.test.cjs`