# HeavenzFire PBR Materials — Agent 66

Three.js MeshPhysicalMaterial presets with bounded shader accents. Stock Three.js physical lighting remains in place; GLSL accents modulate the existing fragment pipeline.

| Preset | PBR baseline | Shader accent |
|---|---|---|
| gem | Transmission, low roughness, IOR, thickness, clearcoat | View-angle Fresnel and restrained spectral tint |
| sheer-fabric | Transparency, double-sided, sheen, depth-write disabled | Procedural screen-space warp/weft weave and alpha modulation |
| gold | Metallic, warm base color, moderate roughness, clearcoat | Brushed directional modulation |

## Usage

~~~ts
import { createHeavenzFireMaterial } from './materials';
const build = createHeavenzFireMaterial('gem', {
  programKey: 'avatar:gemstone:blue:v1',
  parameters: { color: 0x54c8ef },
});
mesh.material = build.material;
build.setTime(clock.elapsedTime);
build.setEffectStrength(0.8);
// Dispose with the owning asset lifecycle:
build.release();
~~~

Equivalent materials should share a stable programKey. Reservations are reference-counted and idempotently released. Use distinct keys when shader-affecting defines or source variants differ. Runtime controls become effective after Three.js invokes onBeforeCompile for the material.

## Shader budget

ShaderCompileBudget admits a bounded number of distinct variants and a bounded sum of preset complexity units. Exhaustion selects the same PBR material without custom GLSL unless allowFallback is false, which fails closed.

**Measurement boundary:** this is a deterministic pre-compilation admission budget, not a measured GPU compiler-time limit. Driver compile duration, shader linking, and device support require a real renderer/context on target hardware.

## Fallbacks

1. Budget denied: PBR-only MeshPhysicalMaterial is returned.
2. WebGL compilation failure: catch renderer compile errors at the application boundary, replace with createPbrFallback(preset), and report the failed preset.
3. Transmission/sheen unsupported or costly: lower those parameters or use the PBR fallback and validate per renderer.

The sheer-fabric weave is intentionally screen-space (gl_FragCoord) so it does not require optional UV attributes. It is not UV-locked and may shift with viewport/camera changes; use a geometry UV pipeline for production garment mapping. Transmission and metallic appearance require suitable scene lighting/environment maps. The library does not create a renderer, environment, lights, or asset lifecycle.

## Validation

Run: node --test tests/materials-contract.test.mjs

Then run a browser/WebGL integration scene and renderer.compile(scene, camera). Capture shader errors, renderer.info.programs, and cold/warm compile timings on each target GPU. Static checks do not substitute for GPU validation.
