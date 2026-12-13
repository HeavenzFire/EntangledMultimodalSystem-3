/**
 * Local-only webcam pipeline for a Three.js in-world display.
 *
 * Data path: getUserMedia -> HTMLVideoElement -> THREE.VideoTexture -> mesh material.
 * No recording, network transport, persistence, audio capture, or remote signaling.
 */
import { listVideoInputs } from "./device-catalog.js";

const STATES = Object.freeze({
  IDLE: "idle",
  REQUESTING: "requesting",
  LIVE: "live",
  STOPPING: "stopping",
  ERROR: "error",
  DISPOSED: "disposed",
});

export class WebcamPipeline {
  constructor({
    mediaDevices = globalThis.navigator?.mediaDevices,
    THREE,
    videoElementFactory = () => document.createElement("video"),
    onStateChange = () => {},
  } = {}) {
    if (!mediaDevices || typeof mediaDevices.getUserMedia !== "function") {
      throw new Error("Camera capture is unavailable. Use HTTPS or localhost in a supported browser.");
    }
    if (!THREE || typeof THREE.VideoTexture !== "function") {
      throw new TypeError("A compatible Three.js namespace is required.");
    }
    this.mediaDevices = mediaDevices;
    this.THREE = THREE;
    this.videoElementFactory = videoElementFactory;
    this.onStateChange = onStateChange;
    this.state = STATES.IDLE;
    this.stream = null;
    this.video = null;
    this.texture = null;
    this.mesh = null;
    this.previousMap = null;
    this.trackHandlers = new Map();
    this.lifecycleHandlers = [];
    this.lastShutdown = null;
    this._stopPromise = null;
  }

  static get STATES() { return STATES; }

  _setState(state, detail = {}) {
    this.state = state;
    this.onStateChange({ state, ...detail });
  }

  async listDevices() {
    if (this.state === STATES.DISPOSED) throw new Error("Pipeline is disposed.");
    return listVideoInputs(this.mediaDevices);
  }

  /**
   * consentGranted must be the result of a direct, affirmative user action.
   * The caller must not invoke this method automatically on page load.
   */
  async start({ consentGranted = false, deviceId } = {}) {
    if (this.state === STATES.DISPOSED) throw new Error("Pipeline is disposed.");
    if (consentGranted !== true) throw new Error("Explicit camera consent is required.");
    if (this.state === STATES.LIVE) {
      if (!deviceId || this.stream?.getVideoTracks?.()[0]?.getSettings?.().deviceId === deviceId) return this.stream;
      await this.stop("device-switch");
    }
    if (this.state === STATES.REQUESTING) throw new Error("Camera permission request is already in progress.");
    this._setState(STATES.REQUESTING);
    try {
      const video = {};
      if (deviceId) video.deviceId = { exact: deviceId };
      const stream = await this.mediaDevices.getUserMedia({ video, audio: false });
      if (this.state === STATES.DISPOSED) {
        for (const track of stream.getTracks()) track.stop();
        throw new Error("Pipeline was disposed while permission was pending.");
      }
      this.stream = stream;
      const element = this.videoElementFactory();
      element.autoplay = false;
      element.muted = true;
      element.playsInline = true;
      element.srcObject = stream;

      this.video = element;
      for (const track of stream.getTracks()) {
        const handler = () => { void this.stop("track-ended"); };
        track.addEventListener?.("ended", handler, { once: true });
        this.trackHandlers.set(track, handler);
        if (!track.addEventListener) track.onended = handler;
      }
      this._installLifecycleGuards();
      await element.play();
      this._setState(STATES.LIVE, { deviceId: stream.getVideoTracks?.()[0]?.getSettings?.().deviceId || deviceId || null });
      return stream;
    } catch (error) {
      if (this.stream) await this.stop("start-failed");
      else if (this.state !== STATES.DISPOSED) this._setState(STATES.ERROR, { error: error?.name || "CaptureError" });
      throw error;
    }
  }

  attachToMesh(mesh) {
    if (this.state !== STATES.LIVE || !this.video || !this.stream) {
      throw new Error("Start the webcam with consent before attaching a display.");
    }
    if (!mesh?.material) throw new TypeError("A Three.js mesh with a material is required.");
    if (this.texture) this.detachFromMesh();
    this.mesh = mesh;
    this.previousMap = mesh.material.map ?? null;
    this.texture = new this.THREE.VideoTexture(this.video);
    if ("SRGBColorSpace" in this.THREE) this.texture.colorSpace = this.THREE.SRGBColorSpace;
    this.texture.minFilter = this.THREE.LinearFilter;
    this.texture.magFilter = this.THREE.LinearFilter;
    mesh.material.map = this.texture;
    mesh.material.needsUpdate = true;
    return this.texture;
  }

  detachFromMesh() {
    if (this.mesh?.material) {
      this.mesh.material.map = this.previousMap;
      this.mesh.material.needsUpdate = true;
    }
    this.texture?.dispose?.();
    this.texture = null;
    this.mesh = null;
    this.previousMap = null;
  }

  _installLifecycleGuards() {
    if (typeof window === "undefined" || this.lifecycleHandlers.length) return;
    const stop = () => { void this.stop("page-lifecycle"); };
    window.addEventListener("pagehide", stop, { once: true });
    window.addEventListener("beforeunload", stop, { once: true });
    this.lifecycleHandlers = [["pagehide", stop], ["beforeunload", stop]];
  }

  _removeLifecycleGuards() {
    if (typeof window !== "undefined") {
      for (const [event, handler] of this.lifecycleHandlers) window.removeEventListener(event, handler);
    }
    this.lifecycleHandlers = [];
  }

  async stop(reason = "user-stop") {
    if (this._stopPromise) return this._stopPromise;
    if (this.state === STATES.DISPOSED) return this.lastShutdown;
    if (!this.stream) {
      this.detachFromMesh();
      this._removeLifecycleGuards();
      if (this.state !== STATES.IDLE) this._setState(STATES.IDLE, { reason });
      return { stopped: true, tracks: [], verified: true, reason };
    }
    this._setState(STATES.STOPPING, { reason });
    const stream = this.stream;
    const video = this.video;
    this._stopPromise = (async () => {
      const tracks = stream.getTracks();
      for (const track of tracks) {
        const handler = this.trackHandlers.get(track);
        if (handler) track.removeEventListener?.("ended", handler);
        if (track.onended && !track.removeEventListener) track.onended = null;
        try { track.stop(); } catch { /* continue stopping remaining tracks */ }
      }
      if (video) {
        try { video.pause?.(); } catch {}
        video.srcObject = null;
        video.removeAttribute?.("src");
        video.load?.();
      }
      this.detachFromMesh();
      this._removeLifecycleGuards();
      const report = tracks.map((track) => ({
        kind: track.kind,
        readyState: track.readyState,
        stopped: track.readyState === "ended",
      }));
      const verified = report.every((track) => track.stopped);
      this.stream = null;
      this.video = null;
      this.trackHandlers.clear();
      this.lastShutdown = { stopped: true, tracks: report, verified, reason };
      this._setState(verified ? STATES.IDLE : STATES.ERROR, { reason, shutdown: this.lastShutdown });
      return this.lastShutdown;
    })();
    try { return await this._stopPromise; }
    finally { this._stopPromise = null; }
  }

  async disconnect() {
    return this.stop("disconnect");
  }

  async dispose() {
    const report = await this.stop("dispose");
    this._removeLifecycleGuards();
    this._setState(STATES.DISPOSED, { shutdown: report });
    return report;
  }
}

export { STATES as WEBCAM_STATES };
