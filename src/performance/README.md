# HeavenzFire Performance Subsystem

Token: `HF-SOPHIA-ROOM-20261213-V1` · Agent 17

## Scope
Browser-runtime primitives for 3D scene performance: rolling frame-time budgets, hysteretic adaptive quality, CPU/optional WebGL2 GPU timing, and bounded asynchronous LOD streaming. The modules are dependency-free ES modules and do not collect telemetry or transmit data.

## Integration
```js
import { FrameBudgetEnforcer } from "./frame-budget.mjs";
import { AdaptiveQualityController } from "./adaptive-quality.mjs";
import { PerformanceProfiler } from "./profiler.mjs";
import { LodStreamer } from "./lod-streamer.mjs";

const budget = new FrameBudgetEnforcer({ targetFps: 60 });
const quality = new AdaptiveQualityController({ initial: "high", onChange: ({current}) => {
  // Map quality tiers to renderer pixel ratio, shadows, postprocessing and particle density.
  renderer.setPixelRatio(current === "low" ? 0.75 : current === "medium" ? 1 : 1.25);
}});
const profiler = new PerformanceProfiler({ gl: renderer.getContext() }); // WebGL2 only for GPU timers
function frame(now) {
  budget.beginFrame(now);
  // update scene + render
  budget.endFrame(now);
  quality.update(budget.snapshot(), now);
  profiler.pollGpu();
}
```

LOD adapter:
```js
const lod = new LodStreamer({
  levels: ["hero", "mid", "impostor"],
  maxConcurrent: 2, maxResident: 48,
  load: async ({key, level, signal}) => assetStore.loadVariant(key, level, {signal}),
  dispose: resource => resource.dispose()
});
await lod.request("sophia-avatar", 0, 100); // higher priority loads first
```

## Measurement and evidence
- Run tests: `node --test src/performance/tests/performance.test.mjs`
- Run CPU microbench: `node src/performance/benchmark.mjs`
- Set workload size with `BENCH_ITERATIONS=50000`.
- Benchmark output is JSON with runtime, OS/architecture, workload median/P95, frame-governor sample, and profiler report. Save the output as a CI artifact to compare the same runner and runtime.
- GPU timing uses `EXT_disjoint_timer_query_webgl2`; results are asynchronous and disjoint samples are intentionally discarded. Unsupported contexts report `gpuTimerSupported: false`.
- Browser GPU, actual display refresh, network streaming and device-specific frame pacing are not simulated by the Node benchmark. Capture those on target browsers/devices before setting production thresholds.

## Operating policy
- 60 FPS is a configurable 16.67 ms budget; use 90/120 FPS targets for XR/high-refresh displays.
- Quality changes move one tier per cooldown interval to prevent oscillation.
- LOD work is priority ordered, concurrency bounded, abortable on replacement/release, and capped by resident count.
- The caller owns asset decoding, network policy, renderer-specific disposal and scene visibility.
