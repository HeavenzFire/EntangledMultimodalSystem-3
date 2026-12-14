# Room composition root

`createRoomCompositionRoot()` is the host boundary for the local-first room runtime. It constructs the room engine, optionally attaches a renderer, sizes the camera from a host element, observes host resizes when `ResizeObserver` is available, and centralizes teardown.

## Headless use

```js
const { createRoomCompositionRoot } = require("./src/room/composition-root");
const runtime = createRoomCompositionRoot({
  engineOptions: { width: 28, depth: 28, height: 9 },
  autoStart: false,
});
runtime.start();
// deterministic stepping is still available through runtime.engine.advance(dt)
runtime.stop();
runtime.dispose();
```

## Browser host with injected renderer

```js
const { WebGLRenderer } = require("three");
const { createRoomCompositionRoot } = require("./src/room/composition-root");
const runtime = createRoomCompositionRoot({
  host: document.querySelector("#room"),
  rendererFactory: () => new WebGLRenderer({ antialias: true }),
  autoStart: true,
});
```

The composition root never creates a renderer unless a factory is supplied. It does not access a camera, microphone, network, filesystem, analytics, or persistence layer. A successfully attached renderer is owned by the room engine and disposed during teardown. The host owns the host element; the composition root removes only the canvas it appended.

## Lifecycle and failure behavior

- `start`, `pause`, and `stop` delegate to the engine and reject calls after disposal.
- `resize()` uses the host's current non-zero bounding box; observed zero-sized boxes are ignored.
- `dispose()` is idempotent, disconnects the observer, stops and disposes the engine, and detaches only the canvas appended by this root.
- If composition fails after renderer creation, partially created resources are released before the error is rethrown.
- `Engine`, `rendererFactory`, and `ResizeObserverClass` are injectable for deterministic tests and non-browser hosts.

## Editor boundary

The room editor remains a separate data-model component. Its documented contract is deterministic layout editing, validation, and JSON import/export with no implicit persistence or network access. This root intentionally does not import the editor from another unmerged branch; a future integration should inject an adapter at the application boundary and retain independent tests for both components.

## Verification

```bash
NODE_PATH=/path/to/three/node_modules node --test tests/room-engine.test.cjs tests/room-composition.test.cjs
```
