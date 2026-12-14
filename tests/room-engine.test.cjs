"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const THREE = require("three");
const {
  RoomEngine,
  RoomStateStore,
  BoxBoundary,
  CameraRig,
} = require("../src/room");
test("scene graph includes room geometry, lighting and independent roots", () => {
  const r = new RoomEngine();
  assert.equal(r.scene.name, "SophiaRoom");
  assert.equal(r.actorRoot.parent, r.scene);
  assert.equal(r.displayRoot.parent, r.scene);
  assert.ok(r.root.getObjectByName("RoomFloor"));
  assert.equal(
    r.root.children.filter((x) => x.name.startsWith("BoundaryWall_")).length,
    4
  );
  assert.ok(r.scene.getObjectByName("KeyLight").castShadow);
  r.dispose();
});
test("state machine rejects illegal transitions, invalid values and unknown fields", () => {
  const s = new RoomStateStore();
  assert.throws(() => s.transition("running"), /Invalid room transition/);
  s.transition("ready");
  s.transition("running");
  s.update({ timeScale: 2 });
  assert.equal(s.snapshot().timeScale, 2);
  assert.throws(() => s.update({ timeScale: 9 }), /timeScale/);
  assert.throws(() => s.update({ fixedDelta: 0 }), /fixedDelta/);
  assert.throws(
    () => s.update({ status: "corrupted" }),
    /Unknown room state field/
  );
  s.dispose();
  assert.throws(() => s.update({ timeScale: 1 }), /disposed/);
});
test("sphere boundary clamps radius and reflects outward velocity", () => {
  const b = new BoxBoundary({
      min: [-2, 0, -2],
      max: [2, 4, 2],
      restitution: 0.5,
    }),
    p = new THREE.Vector3(3, 2, -3),
    v = new THREE.Vector3(4, 0, -6),
    c = b.constrain(p, v, 0.5);
  assert.deepEqual(
    c.map((x) => [x.axis, x.side]),
    [
      ["x", "max"],
      ["z", "min"],
    ]
  );
  assert.deepEqual(p.toArray(), [1.5, 2, -1.5]);
  assert.deepEqual(v.toArray(), [-2, 0, 3]);
  assert.equal(b.containsPoint(p, 0.5), true);
  assert.throws(() => b.constrain(p, v, 99), /exceeds boundary/);
  assert.throws(() => b.constrain(p, v, NaN), /radius/);
});
test("camera orbit clamps zoom and follow tracks a target", () => {
  const camera = new THREE.PerspectiveCamera(),
    rig = new CameraRig(camera, { damping: 0 }),
    before = camera.position.clone();
  rig.setOrbit({ theta: 1.2, phi: 0, distance: 100 });
  rig.update(1 / 60);
  assert.notDeepEqual(camera.position.toArray(), before.toArray());
  assert.equal(rig.distance, rig.maxDistance);
  const target = new THREE.Group();
  target.position.set(4, 0, 2);
  rig.setFollowTarget(target);
  rig.setMode("follow");
  rig.update(1);
  assert.ok(rig.target.distanceTo(new THREE.Vector3(4, 0, 2)) < 1e-9);
  assert.ok(camera.position.distanceTo(new THREE.Vector3(4, 2.2, 7)) < 1e-6);
  assert.throws(() => rig.setMode("sideways"), /mode/);
  assert.throws(() => rig.setOrbit({ theta: NaN }), /finite/);
});
test("fixed-step simulation is deterministic and reports dropped work", () => {
  const r = new RoomEngine({ fixedDelta: 0.02, maxSubSteps: 2 }),
    mesh = new THREE.Mesh(
      new THREE.BoxGeometry(),
      new THREE.MeshStandardMaterial()
    );
  r.addActor("sophia", mesh, {
    radius: 0.25,
    velocity: new THREE.Vector3(1, 0, 0),
  });
  r.start();
  assert.equal(r.advance(0.05), 2);
  assert.ok(Math.abs(r.state.snapshot().simulationTime - 0.04) < 1e-12);
  assert.ok(Math.abs(mesh.position.x - 0.04) < 1e-12);
  r.advance(0.2);
  assert.ok(r.state.snapshot().droppedSteps > 0);
  r.pause();
  assert.equal(r.state.status, "paused");
  r.stop();
  assert.equal(r.state.status, "ready");
  r.start();
  r.stop();
  assert.equal(r.state.status, "ready");
  r.dispose();
});
test("failed actor admission is atomic", () => {
  const r = new RoomEngine(),
    actor = new THREE.Group();
  actor.position.set(0, 1, 0);
  assert.throws(
    () => r.addActor("too-large", actor, { radius: 100 }),
    /exceeds boundary/
  );
  assert.equal(r.actors.size, 0);
  assert.equal(actor.parent, null);
  assert.deepEqual(actor.position.toArray(), [0, 1, 0]);
  r.dispose();
});
test("renderer disposal respects ownership and teardown is idempotent", () => {
  let count = 0;
  const renderer = {
    render() {},
    dispose() {
      count++;
    },
    shadowMap: {},
  };
  const a = new RoomEngine();
  a.attachRenderer(renderer);
  a.dispose();
  a.dispose();
  assert.equal(count, 0);
  assert.throws(() => a.render(), /disposed/);
  const b = new RoomEngine();
  b.attachRenderer(renderer, { ownsRenderer: true });
  b.dispose();
  assert.equal(count, 1);
});
test("invalid dimensions, duplicate actor IDs and viewport sizes fail closed", () => {
  assert.throws(() => new RoomEngine({ width: 0 }), /dimensions/);
  const r = new RoomEngine();
  r.addActor("one", new THREE.Group());
  assert.throws(() => r.addActor("one", new THREE.Group()), /unique/);
  assert.throws(() => r.resize(0, 100), /positive/);
  r.dispose();
});
test("dispose releases engine environment but preserves caller-owned actor and display resources", () => {
  const r = new RoomEngine();
  const actorGeometry = new THREE.BoxGeometry();
  const actorMaterial = new THREE.MeshStandardMaterial();
  const displayGeometry = new THREE.PlaneGeometry();
  const displayMaterial = new THREE.MeshBasicMaterial();
  let actorGeometryDisposed = false;
  let actorMaterialDisposed = false;
  let displayGeometryDisposed = false;
  let displayMaterialDisposed = false;
  actorGeometry.addEventListener("dispose", () => { actorGeometryDisposed = true; });
  actorMaterial.addEventListener("dispose", () => { actorMaterialDisposed = true; });
  displayGeometry.addEventListener("dispose", () => { displayGeometryDisposed = true; });
  displayMaterial.addEventListener("dispose", () => { displayMaterialDisposed = true; });
  const actor = new THREE.Mesh(actorGeometry, actorMaterial);
  const display = new THREE.Mesh(displayGeometry, displayMaterial);
  r.addActor("caller-owned-actor", actor);
  r.addDisplay(display);
  let environmentDisposed = false;
  r.root.getObjectByName("RoomFloor").geometry.addEventListener(
    "dispose", () => { environmentDisposed = true; }
  );
  r.dispose();
  assert.equal(environmentDisposed, true);
  assert.equal(actorGeometryDisposed, false);
  assert.equal(actorMaterialDisposed, false);
  assert.equal(displayGeometryDisposed, false);
  assert.equal(displayMaterialDisposed, false);
  // Caller remains responsible for its own resource cleanup.
  actorGeometry.dispose();
  actorMaterial.dispose();
  displayGeometry.dispose();
  displayMaterial.dispose();
});
