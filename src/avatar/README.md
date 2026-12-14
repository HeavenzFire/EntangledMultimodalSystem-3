# Sophia Avatar Controller — Agent 2
Token: `HF-SOPHIA-ROOM-20261213-V1`

## Features
- Articulated Three.js scene-graph rig with named joints and four IK target handles.
- Deterministic `idle`, `walk`, `run`, `turn`, and `gesture` states; gesture holds both arms overhead.
- WASD movement, Shift sprint, arrow-key turning, pointer-lock mouse look, orbit camera.
- Optional capsule collision adapter and rectangular-room bounds/obstacle resolver.
- No network, telemetry, webcam access, recording, or external asset dependency.

## Integration
```js
import * as THREE from "three";
import {createProceduralAvatarRig} from "./src/avatar/procedural-rig.mjs";
import {AvatarController,RoomBoundsCollider} from "./src/avatar/avatar-controller.mjs";
import {registerAvatarEventContract} from "./src/avatar/event-contract.mjs";
registerAvatarEventContract(eventBus.registry);
const rig=createProceduralAvatarRig(THREE); scene.add(rig.root);
const controller=new AvatarController({rig,camera,domElement:renderer.domElement,
 collisionWorld:new RoomBoundsCollider({minX:-5,maxX:5,minZ:-5,maxZ:5,
 obstacles:[{minX:-1,maxX:1,minZ:-1,maxZ:1}]})});
function frame(dt){controller.update(dt);renderer.render(scene,camera);}
// teardown: controller.dispose(); rig.dispose(); scene.remove(rig.root);
```
Click the render surface to request pointer lock; Escape exits it. The browser owns that lifecycle. Movement shortcuts are ignored while editable controls have focus.

## Rig and physics contracts
`rig.root` is the scene root; `rig.bones` contains named transforms. Geometry is procedural and
poseable, not a production skinned GLTF/VRM or motion-capture asset. `rig.metadata.ik.chains`
defines limb chains and `rig.ikTargets` exposes root-local targets for a future CCD/FABRIK solver. No solver
is claimed. `onStateChange` receives an immutable `{previousState,state,elapsed,position,yaw}` snapshot. The host composition root must build and publish the canonical `heavenzfire.event.v1` envelope using the registered event contract and authenticated producer; the controller never invents stream IDs, sequence numbers, logical clocks, or producer identity. Collision worlds implement `resolveCapsule({from,to,radius,height,delta}) -> {x,z}`
or `resolveMotion(from,to,capsule) -> {x,z}`. Use a host physics adapter for arbitrary meshes.

## Verification
`node --test tests/avatar-controller.test.mjs tests/avatar-controller-hardening.test.mjs tests/avatar-rig-transform.test.mjs`
The automated suite covers state transitions, overhead pose, diagonal speed normalization,
collision response, obstacle/bounds resolution, root-local IK target placement, observer isolation and teardown. Browser
integration should additionally verify rendered proportions/shadows, pointer lock and room physics.
