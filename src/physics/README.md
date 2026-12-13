# Agent 9 — Physics and Interaction

Dependency-free CommonJS kernel. Units: metres, seconds, kilograms and radians; +Y is world-up.

- \`RigidBody\`: stable IDs, finite input validation, AABB extents, static/dynamic/kinematic flags, collision filters, restitution, friction and force accumulation.
- \`PhysicsWorld\`: 120 Hz fixed-step accumulator, bounded catch-up after tab suspension, stable ID ordering, sweep-and-prune broadphase, iterative AABB penetration correction and restitution/friction impulses.
- \`GravityField\`: \`uniform\`, \`zero-g\`, \`radial\` and \`custom\` modes.
- \`GrabController\`: begin/move/update/release lifecycle, spring-damper force, force cap and break-distance release.
- \`HingedDoor\`: torque input, damping, optional motor target, hard angular stops and \`closed\`/\`moving\`/\`open\` state.

## Run

\`\`\`bash
node --test tests/physics.test.js
\`\`\`

## Renderer integration

Interpolate \`previousPosition\` to \`position\` with \`step().alpha\`. Call \`GrabController.update()\` once per simulation tick before \`world.step()\`; release on pointer loss, object removal or teardown. Rotate a Three.js door mesh about its hinge pivot using \`door.angle\`.

## Explicit limits

Collision shapes are axis-aligned boxes. This kernel does not implement swept-volume CCD, mesh/convex collision, rotational rigid-body dynamics, articulated constraints or production-grade sleeping. Fast bodies can tunnel through thin geometry; keep speeds and collider thickness appropriate or replace/augment this solver with a mature physics engine before high-speed or safety-critical use. The sequential solver is deterministic for a fixed runtime/input order, not guaranteed bitwise-identical across platforms.
