# Sophia Form Pipeline

Agent 10 — HF-SOPHIA-ROOM-20261213-V1

## Deliverables
- sophia-profile.mjs: versioned identity, palette, proportions, LOD thresholds, validation.
- sophia-form.mjs: dependency-injected Three.js assembly pipeline.
- tests/sophia-form-profile.test.mjs: Node built-in tests for profile invariants.

## Host integration
The host supplies its Three.js namespace and rig anchors. Example:

```js
import * as THREE from "three";
import { createSophiaForm } from "./sophia-form.mjs";

const form = createSophiaForm({
  THREE, parent: scene, quality: "high",
  anchors: {
    head: rig.getObjectByName("Head"),
    neck: rig.getObjectByName("Neck"),
    rightUpperArm: rig.getObjectByName("RightArm"),
    pelvis: rig.getObjectByName("Hips")
  }
});
renderer.setAnimationLoop(() => {
  form.update(clock.getDelta(), { wind: 0.25, bodySway: 0.12 });
  renderer.render(scene, camera);
});
form.updateLOD(camera.position.distanceTo(character.position));
```

Validate bone coordinate spaces and offsets against the actual rig. The procedural form does not create a face, anatomical body, or skeleton. Hair and tattoo overlays use the module's local coordinate convention and require retargeting validation.

## Rendering and simulation boundaries
- PBR materials use MeshStandardMaterial and MeshPhysicalMaterial. The host must supply an HDR environment and configure its renderer.
- Gown deformation is a bounded radial-mesh wind/body-sway hook with normal recomputation, not a collision-aware cloth solver.
- Hair uses deterministic tress geometry and a damped root sway hook, not strand-level dynamics.
- LOD chooses high/medium/low budgets. setLOD reports when rebuilding is required; it does not claim to mutate existing topology.
- Tattoo is a procedural ornament overlay. Production skin integration should use a UV texture/decal on the actual right-arm mesh.
- No external asset downloads, telemetry, recording, or network requests.

## Verification
Run from repository root:

```bash
node --test tests/sophia-form-profile.test.mjs
```

Tests cover profile identity and schema invariants only. They do not validate WebGL rendering, rig alignment, cloth/hair collisions, frame time, or visual likeness. Those require the host scene and selected rig.
