"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { createRoomCompositionRoot, RoomEngine } = require("../src/room");

function fakeEngine() {
  return class {
    constructor(options) {
      this.options = options;
      this.renderer = null;
      this.calls = [];
    }
    attachRenderer(renderer, ownership) {
      this.renderer = renderer;
      this.ownership = ownership;
      this.calls.push("attachRenderer");
    }
    resize(width, height) { this.calls.push(["resize", width, height]); }
    start() { this.calls.push("start"); return true; }
    pause() { this.calls.push("pause"); return true; }
    stop() { this.calls.push("stop"); }
    dispose() { this.calls.push("dispose"); }
  };
}

test("composes a headless runtime without touching browser globals", () => {
  const Engine = fakeEngine();
  const root = createRoomCompositionRoot({ Engine, engineOptions: { width: 12 } });
  assert.equal(root.renderer, null);
  assert.equal(root.engine.options.width, 12);
  assert.equal(root.start(), true);
  assert.equal(root.pause(), true);
  assert.equal(root.dispose(), true);
  assert.equal(root.dispose(), false);
  assert.deepEqual(root.engine.calls, ["start", "pause", "stop", "dispose"]);
  assert.throws(() => root.start(), /disposed/);
});

test("attaches an owned renderer, sizes it, observes host and removes canvas", () => {
  const Engine = fakeEngine();
  const canvas = { parentNode: null };
  const host = {
    children: [],
    appendChild(node) { this.children.push(node); node.parentNode = this; },
    removeChild(node) {
      this.children = this.children.filter((child) => child !== node);
      node.parentNode = null;
    },
    getBoundingClientRect() { return { width: 800, height: 600 }; },
  };
  let observerCallback;
  let disconnected = false;
  class Observer {
    constructor(callback) { observerCallback = callback; }
    observe(target) { this.target = target; }
    disconnect() { disconnected = true; }
  }
  const renderer = { domElement: canvas, render() {}, dispose() {} };
  const root = createRoomCompositionRoot({
    Engine, host, ResizeObserverClass: Observer,
    rendererFactory: () => renderer,
  });
  assert.equal(host.children[0], canvas);
  assert.deepEqual(root.engine.ownership, { ownsRenderer: true });
  assert.ok(root.engine.calls.some((call) => Array.isArray(call) && call[1] === 800));
  observerCallback([{ target: host, contentRect: { width: 1024, height: 768 } }]);
  assert.ok(root.engine.calls.some((call) => Array.isArray(call) && call[1] === 1024));
  assert.equal(root.dispose(), true);
  assert.equal(disconnected, true);
  assert.equal(host.children.length, 0);
  assert.equal(canvas.parentNode, null);
});

test("rejects invalid renderer factories and cleans up partially composed resources", () => {
  const Engine = fakeEngine();
  assert.throws(() => createRoomCompositionRoot({ Engine, rendererFactory: () => ({}) }), /host/);
  const host = { appendChild() {}, getBoundingClientRect: () => ({ width: 0, height: 0 }) };
  let disposed = 0;
  class FailingEngine extends Engine {
    attachRenderer() { throw new Error("attach failed"); }
  }
  assert.throws(() => createRoomCompositionRoot({
    Engine: FailingEngine, host,
    rendererFactory: () => ({ render() {}, dispose() { disposed++; } }),
  }), /attach failed/);
  assert.equal(disposed, 1);
  assert.throws(() => createRoomCompositionRoot({ Engine, autoStart: "yes" }), /autoStart/);
});

test("package entry point composes the real RoomEngine in headless mode", () => {
  const root = createRoomCompositionRoot({ engineOptions: { fixedDelta: 1 / 60 } });
  assert.ok(root.engine instanceof RoomEngine);
  assert.equal(root.start(), true);
  assert.equal(root.engine.advance(1 / 60), 1);
  root.stop();
  assert.equal(root.dispose(), true);
  assert.throws(() => root.start(), /disposed/);
});

test("teardown attempts every cleanup even when engine stop fails", () => {
  const Engine = fakeEngine();
  const canvas = { parentNode: null };
  const host = {
    appendChild(node) { node.parentNode = this; },
    removeChild(node) { node.parentNode = null; },
    getBoundingClientRect() { return { width: 10, height: 10 }; },
  };
  let disconnected = false;
  class Observer {
    constructor() {}
    observe() {}
    disconnect() { disconnected = true; }
  }
  class StopFailingEngine extends Engine {
    stop() { this.calls.push("stop"); throw new Error("stop failure"); }
  }
  const root = createRoomCompositionRoot({
    Engine: StopFailingEngine, host, ResizeObserverClass: Observer,
    rendererFactory: () => ({ domElement: canvas, render() {}, dispose() {} }),
  });
  assert.throws(() => root.dispose(), /stop failure/);
  assert.equal(disconnected, true);
  assert.equal(canvas.parentNode, null);
  assert.ok(root.engine.calls.includes("dispose"));
  assert.equal(root.dispose(), false);
});
