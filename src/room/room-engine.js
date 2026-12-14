"use strict";
const THREE = require("three");
const { RoomStateStore } = require("./room-state");
const { BoxBoundary } = require("./collision-boundary");
const { CameraRig } = require("./camera-rig");
class RoomEngine {
  constructor({
    width = 24,
    depth = 24,
    height = 8,
    fixedDelta = 1 / 60,
    maxSubSteps = 5,
    boundaryRestitution = 0,
    three = THREE,
  } = {}) {
    if (
      ![width, depth, height, fixedDelta].every(Number.isFinite) ||
      width <= 0 ||
      depth <= 0 ||
      height <= 0 ||
      fixedDelta <= 0 ||
      fixedDelta > 0.1
    )
      throw new RangeError(
        "Room dimensions and fixedDelta must be positive finite values"
      );
    if (!Number.isInteger(maxSubSteps) || maxSubSteps < 1 || maxSubSteps > 30)
      throw new RangeError("maxSubSteps must be an integer within [1, 30]");
    this.THREE = three;
    this.width = width;
    this.depth = depth;
    this.height = height;
    this.maxSubSteps = maxSubSteps;
    this.state = new RoomStateStore({ fixedDelta });
    this.scene = new three.Scene();
    this.scene.name = "SophiaRoom";
    this.scene.background = new three.Color(0x080d19);
    this.scene.fog = new three.Fog(
      0x080d19,
      Math.max(width, depth) * 0.65,
      Math.max(width, depth) * 2.5
    );
    this.root = new three.Group();
    this.root.name = "RoomRoot";
    this.actorRoot = new three.Group();
    this.actorRoot.name = "ActorRoot";
    this.displayRoot = new three.Group();
    this.displayRoot.name = "DisplayRoot";
    this.scene.add(this.root, this.actorRoot, this.displayRoot);
    this.boundary = new BoxBoundary({
      min: [-width / 2, 0, -depth / 2],
      max: [width / 2, height, depth / 2],
      restitution: boundaryRestitution,
    });
    this.actors = new Map();
    this._accumulator = 0;
    this._raf = null;
    this._lastFrame = null;
    this._disposed = false;
    this.renderer = null;
    this._ownsRenderer = false;
    this._buildEnvironment();
    this.camera = new three.PerspectiveCamera(55, 16 / 9, 0.1, 250);
    this.camera.name = "RoomCamera";
    this.cameraRig = new CameraRig(this.camera);
    this.state.transition("ready");
  }
  _buildEnvironment() {
    const T = this.THREE;
    const floor = new T.Mesh(
      new T.PlaneGeometry(this.width, this.depth),
      new T.MeshStandardMaterial({
        color: 0x182338,
        roughness: 0.82,
        metalness: 0.18,
      })
    );
    floor.name = "RoomFloor";
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    this.root.add(floor);
    const wm = new T.MeshStandardMaterial({
      color: 0x24344e,
      roughness: 0.92,
      metalness: 0.08,
      transparent: true,
      opacity: 0.38,
      side: T.DoubleSide,
    });
    const specs = [
      [this.width, this.height, 0.18, 0, this.height / 2, -this.depth / 2],
      [this.width, this.height, 0.18, 0, this.height / 2, this.depth / 2],
      [0.18, this.height, this.depth, -this.width / 2, this.height / 2, 0],
      [0.18, this.height, this.depth, this.width / 2, this.height / 2, 0],
    ];
    specs.forEach(([w, h, d, x, y, z], i) => {
      const wall = new T.Mesh(new T.BoxGeometry(w, h, d), wm);
      wall.name = `BoundaryWall_${i}`;
      wall.position.set(x, y, z);
      wall.receiveShadow = true;
      this.root.add(wall);
    });
    const grid = new T.GridHelper(
      Math.max(this.width, this.depth),
      Math.max(this.width, this.depth),
      0x527da8,
      0x263a55
    );
    grid.name = "FloorGrid";
    grid.position.y = 0.012;
    this.root.add(grid);
    const ambient = new T.HemisphereLight(0xb9d7ff, 0x172033, 1.15);
    ambient.name = "AmbientHemisphere";
    this.scene.add(ambient);
    const key = new T.DirectionalLight(0xffe5c2, 2.4);
    key.name = "KeyLight";
    key.position.set(-7, 12, 5);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.camera.left = -this.width;
    key.shadow.camera.right = this.width;
    key.shadow.camera.top = this.depth;
    key.shadow.camera.bottom = -this.depth;
    key.shadow.bias = -0.00015;
    this.scene.add(key);
    const fill = new T.PointLight(
      0x5c9cff,
      35,
      Math.max(this.width, this.depth) * 1.5,
      2
    );
    fill.name = "BlueFill";
    fill.position.set(this.width * 0.3, this.height * 0.65, -this.depth * 0.3);
    this.scene.add(fill);
  }
  attachRenderer(renderer, { ownsRenderer = false } = {}) {
    this._assertLive();
    if (!renderer || typeof renderer.render !== "function")
      throw new TypeError("renderer must expose render(scene, camera)");
    if (this.renderer && this._ownsRenderer) this.renderer.dispose?.();
    this.renderer = renderer;
    this._ownsRenderer = Boolean(ownsRenderer);
    if ("shadowMap" in renderer) renderer.shadowMap.enabled = true;
    if ("outputColorSpace" in renderer && this.THREE.SRGBColorSpace)
      renderer.outputColorSpace = this.THREE.SRGBColorSpace;
    return renderer;
  }
  resize(width, height) {
    this._assertLive();
    if (!(width > 0 && height > 0))
      throw new RangeError("viewport dimensions must be positive");
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer?.setSize?.(width, height, false);
  }
  addActor(
    id,
    object3D,
    { radius = 0.35, velocity = new this.THREE.Vector3() } = {}
  ) {
    this._assertLive();
    if (typeof id !== "string" || !id.trim() || this.actors.has(id))
      throw new Error("actor id must be unique and non-empty");
    if (!object3D?.isObject3D)
      throw new TypeError("actor must be a THREE.Object3D");
    if (!Number.isFinite(radius) || radius < 0)
      throw new RangeError("actor radius must be non-negative");
    if (!velocity?.isVector3)
      throw new TypeError("actor velocity must be a THREE.Vector3");
    const safePosition = object3D.position.clone(),
      safeVelocity = velocity.clone(),
      contacts = this.boundary.constrain(safePosition, safeVelocity, radius);
    object3D.position.copy(safePosition);
    const actor = { id, object3D, radius, velocity: safeVelocity, contacts };
    this.actors.set(id, actor);
    this.actorRoot.add(object3D);
    object3D.traverse((n) => {
      if (n.isMesh) {
        n.castShadow = true;
        n.receiveShadow = true;
      }
    });
    return actor;
  }
  removeActor(id) {
    const a = this.actors.get(id);
    if (!a) return false;
    this.actorRoot.remove(a.object3D);
    this.actors.delete(id);
    return true;
  }
  addDisplay(object3D) {
    this._assertLive();
    if (!object3D?.isObject3D)
      throw new TypeError("display must be a THREE.Object3D");
    this.displayRoot.add(object3D);
    return object3D;
  }
  start() {
    this._assertLive();
    if (this.state.status === "running") return false;
    this.state.transition("running");
    this._lastFrame = null;
    const request = globalThis.requestAnimationFrame;
    if (typeof request !== "function") return true;
    const frame = (ts) => {
      if (this.state.status !== "running" || this._disposed) return;
      const now = ts / 1000,
        elapsed =
          this._lastFrame === null
            ? 0
            : Math.max(0, Math.min(now - this._lastFrame, 0.25));
      this._lastFrame = now;
      this.advance(elapsed);
      this.render();
      this._raf = request(frame);
    };
    this._raf = request(frame);
    return true;
  }
  pause() {
    if (this.state.status !== "running") return false;
    this.state.transition("paused");
    this._cancelFrame();
    return true;
  }
  advance(realDeltaSeconds) {
    this._assertLive();
    if (!Number.isFinite(realDeltaSeconds) || realDeltaSeconds < 0)
      throw new RangeError("delta must be finite and non-negative");
    if (this.state.status !== "running") return 0;
    const s = this.state.snapshot(),
      fixed = s.fixedDelta;
    this._accumulator += Math.min(realDeltaSeconds, 0.25) * s.timeScale;
    let steps = 0;
    while (this._accumulator >= fixed && steps < this.maxSubSteps) {
      this._simulate(fixed);
      this._accumulator -= fixed;
      steps++;
    }
    if (this._accumulator >= fixed) {
      const dropped = Math.floor(this._accumulator / fixed);
      this._accumulator %= fixed;
      this.state.update({
        droppedSteps: this.state.snapshot().droppedSteps + dropped,
      });
    }
    this.cameraRig.update(realDeltaSeconds);
    return steps;
  }
  _simulate(dt) {
    for (const a of this.actors.values()) {
      a.object3D.position.addScaledVector(a.velocity, dt);
      a.contacts = this.boundary.constrain(
        a.object3D.position,
        a.velocity,
        a.radius
      );
    }
    this.state.update({
      simulationTime: this.state.snapshot().simulationTime + dt,
    });
  }
  render() {
    this._assertLive();
    if (!this.renderer) return false;
    this.renderer.render(this.scene, this.camera);
    return true;
  }
  stop() {
    if (this.state.status === "running" || this.state.status === "paused")
      this.state.transition("ready");
    this._cancelFrame();
    this._lastFrame = null;
  }
  _cancelFrame() {
    if (
      this._raf !== null &&
      typeof globalThis.cancelAnimationFrame === "function"
    )
      globalThis.cancelAnimationFrame(this._raf);
    this._raf = null;
  }
  dispose() {
    if (this._disposed) return;
    this._cancelFrame();
    this._disposed = true;
    const disposed = new Set();
    // The engine owns only its environment subtree. Actor and display objects are
    // caller-owned; disposing them here would violate the addActor/addDisplay contract.
    this.root.traverse((n) => {
      if (n.geometry && !disposed.has(n.geometry)) {
        n.geometry.dispose();
        disposed.add(n.geometry);
      }
      if (n.material)
        for (const m of Array.isArray(n.material) ? n.material : [n.material])
          if (!disposed.has(m)) {
            for (const v of Object.values(m))
              if (v?.isTexture && !disposed.has(v)) {
                v.dispose();
                disposed.add(v);
              }
            m.dispose();
            disposed.add(m);
          }
    });
    if (this.renderer && this._ownsRenderer) this.renderer.dispose?.();
    this.renderer = null;
    this.actors.clear();
    this.state.dispose();
  }
  _assertLive() {
    if (this._disposed) throw new Error("RoomEngine is disposed");
  }
}
module.exports = { RoomEngine, RoomStateStore, BoxBoundary, CameraRig };