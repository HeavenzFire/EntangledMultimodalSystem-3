"use strict";

const { RoomEngine } = require("./room-engine");

/**
 * Compose the local-first room runtime without assuming a browser or GPU.
 * Renderer creation is opt-in; callers own the host element, this root owns
 * any renderer it successfully attaches, and RoomEngine owns its scene data.
 */
function createRoomCompositionRoot({
  Engine = RoomEngine,
  engineOptions = {},
  host = null,
  rendererFactory = null,
  ResizeObserverClass =
    typeof globalThis !== "undefined" ? globalThis.ResizeObserver : undefined,
  autoStart = false,
} = {}) {
  if (typeof Engine !== "function")
    throw new TypeError("Engine must be a constructor");
  if (rendererFactory !== null && typeof rendererFactory !== "function")
    throw new TypeError("rendererFactory must be a function");
  if (rendererFactory && (!host || typeof host.appendChild !== "function"))
    throw new TypeError("a host with appendChild is required for a renderer");
  if (typeof autoStart !== "boolean")
    throw new TypeError("autoStart must be a boolean");

  const engine = new Engine(engineOptions);
  let renderer = null;
  let observer = null;
  let canvasAttached = false;
  let disposed = false;

  const assertLive = () => {
    if (disposed) throw new Error("Room composition root is disposed");
  };

  const resizeFromHost = () => {
    if (disposed || !host || typeof host.getBoundingClientRect !== "function")
      return false;
    const rect = host.getBoundingClientRect();
    if (!rect || !(rect.width > 0 && rect.height > 0)) return false;
    engine.resize(rect.width, rect.height);
    return true;
  };

  try {
    if (rendererFactory) {
      renderer = rendererFactory({ host, engine });
      if (!renderer || typeof renderer.render !== "function")
        throw new TypeError("rendererFactory must return a renderer");
      engine.attachRenderer(renderer, { ownsRenderer: true });
      if (renderer.domElement && renderer.domElement.parentNode !== host) {
        host.appendChild(renderer.domElement);
        canvasAttached = true;
      }
      resizeFromHost();
    }

    if (host && typeof ResizeObserverClass === "function") {
      observer = new ResizeObserverClass((entries) => {
        if (disposed) return;
        const entry = Array.isArray(entries)
          ? entries.find((item) => item && item.target === host)
          : null;
        const box = entry && entry.contentRect;
        if (box && box.width > 0 && box.height > 0)
          engine.resize(box.width, box.height);
        else
          resizeFromHost();
      });
      observer.observe(host);
    }

    if (autoStart) engine.start();
  } catch (error) {
    observer?.disconnect?.();
    if (renderer && engine.renderer !== renderer) renderer.dispose?.();
    engine.dispose?.();
    if (canvasAttached && typeof host.removeChild === "function")
      host.removeChild(renderer.domElement);
    throw error;
  }

  const api = {
    engine,
    renderer,
    start() {
      assertLive();
      return engine.start();
    },
    pause() {
      assertLive();
      return engine.pause();
    },
    stop() {
      assertLive();
      return engine.stop();
    },
    resize: resizeFromHost,
    dispose() {
      if (disposed) return false;
      disposed = true;
      observer?.disconnect?.();
      engine.stop?.();
      engine.dispose?.();
      if (
        canvasAttached &&
        host &&
        typeof host.removeChild === "function" &&
        renderer?.domElement?.parentNode === host
      )
        host.removeChild(renderer.domElement);
      return true;
    },
  };
  return Object.freeze(api);
}

module.exports = { createRoomCompositionRoot };
