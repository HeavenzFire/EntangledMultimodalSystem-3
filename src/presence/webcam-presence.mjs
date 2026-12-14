/**
 * User-gesture-driven, local-only webcam acquisition controller.
 * Delegates consent authorization and lifecycle events to PresenceAdapter.
 * Never reads frames, records, uploads, persists, or opens network connections.
 */
const stopStream = (stream) => {
  for (const track of stream?.getTracks?.() ?? []) {
    try { track.stop(); } catch { /* stop remaining tracks */ }
  }
};

export class WebcamPresence {
  constructor({ mediaDevices, presenceAdapter, previewElement = null } = {}) {
    if (typeof mediaDevices?.getUserMedia !== "function") throw new TypeError("mediaDevices.getUserMedia is required");
    if (typeof presenceAdapter?.attach !== "function" || typeof presenceAdapter?.detach !== "function") {
      throw new TypeError("presenceAdapter.attach and detach are required");
    }
    this.mediaDevices = mediaDevices;
    this.presenceAdapter = presenceAdapter;
    this.previewElement = previewElement;
    this.stream = null;
    this.state = "idle";
    this._generation = 0;
    this._pending = false;
    this._endedHandler = null;
  }

  health() {
    return Object.freeze({
      status: this.state === "disposed" ? "stopped" : "healthy",
      state: this.state,
      camera_attached: Boolean(this.stream),
      frame_access: false,
      recording: false,
      network_access: false,
      persistence: false,
    });
  }

  /** Call directly from an explicit user action (e.g. a Start camera button). */
  async start({ consentRef, capabilityRef, video = true } = {}) {
    if (this.state === "disposed") return { ok: false, reason: "disposed" };
    if (this.stream || this._pending) return { ok: false, reason: "already_active_or_pending" };
    if (typeof consentRef !== "string" || !consentRef.trim() ||
        typeof capabilityRef !== "string" || !capabilityRef.trim()) {
      return { ok: false, reason: "consent_references_required" };
    }

    const generation = ++this._generation;
    this._pending = true;
    this.state = "requesting_permission";
    let stream;
    try {
      // This is the only device-acquisition call and is never made at construction.
      stream = await this.mediaDevices.getUserMedia({ audio: false, video });
    } catch (error) {
      this._pending = false;
      if (generation === this._generation && this.state !== "disposed") this.state = "denied";
      else if (this.state !== "disposed") this.state = "idle";
      return {
        ok: false,
        reason: generation === this._generation ? "permission_unavailable" : "request_cancelled",
        errorName: typeof error?.name === "string" ? error.name : "Error",
      };
    }

    if (generation !== this._generation || this.state === "disposed") {
      stopStream(stream);
      this._pending = false;
      if (this.state !== "disposed") this.state = "idle";
      return { ok: false, reason: "request_cancelled" };
    }

    const tracks = stream?.getTracks?.() ?? [];
    if (!tracks.length || tracks.some((track) => track.kind !== "video")) {
      stopStream(stream);
      this._pending = false;
      this.state = "error";
      return { ok: false, reason: "invalid_camera_stream" };
    }

    this.state = "authorizing";
    let attached;
    try {
      attached = await this.presenceAdapter.attach({ kind: "camera", stream, consentRef, capabilityRef });
    } catch {
      stopStream(stream);
      this._pending = false;
      if (generation !== this._generation || this.state === "disposed") {
        if (this.state !== "disposed") this.state = "idle";
        return { ok: false, reason: "request_cancelled" };
      }
      this.state = "error";
      return { ok: false, reason: "presence_adapter_unavailable" };
    }

    if (generation !== this._generation || this.state === "disposed") {
      // A stop/cancel can race an authorization promise. Never retain a late grant.
      try { await this.presenceAdapter.detach("camera", "request_cancelled"); } catch { /* tracks still stopped below */ }
      stopStream(stream);
      this._pending = false;
      if (this.state !== "disposed") this.state = "idle";
      return { ok: false, reason: "request_cancelled" };
    }

    this._pending = false;
    if (!attached?.ok) {
      stopStream(stream);
      this.state = attached?.decision === -1 ? "denied" : "blocked";
      return { ok: false, reason: attached?.reason ?? "authorization_not_granted", decision: attached?.decision ?? 0 };
    }

    this.stream = stream;
    this.state = "active";
    this._endedHandler = () => { void this.stop("track_ended"); };
    for (const track of tracks) track.addEventListener?.("ended", this._endedHandler, { once: true });
    if (this.previewElement) {
      this.previewElement.muted = true;
      this.previewElement.playsInline = true;
      this.previewElement.srcObject = stream;
      try { await this.previewElement.play?.(); } catch { /* preview autoplay is non-authoritative */ }
    }
    return { ok: true, state: "active", trackCount: tracks.length, preview: Boolean(this.previewElement) };
  }

  /** Invalidates an unresolved permission request; late grants are stopped. */
  cancelPending() {
    if (!this._pending) return false;
    ++this._generation;
    // Keep the in-flight lock until the unresolved browser/host promise settles.
    // This prevents a second acquisition racing a late authorization result.
    if (this.state !== "disposed") this.state = "canceling";
    return true;
  }

  async stop(reason = "user_stopped") {
    if (this.state === "disposed") return { ok: true, stopped: false };
    ++this._generation;
    if (this._pending && this.state !== "disposed") this.state = "canceling";
    const stream = this.stream;
    this.stream = null;
    if (this.previewElement) {
      try { this.previewElement.pause?.(); } catch { /* best effort */ }
      this.previewElement.srcObject = null;
    }
    if (stream) {
      for (const track of stream.getTracks?.() ?? []) track.removeEventListener?.("ended", this._endedHandler);
      try { await this.presenceAdapter.detach("camera", reason); }
      finally { stopStream(stream); }
    }
    if (this.state !== "disposed") this.state = "idle";
    return { ok: true, stopped: Boolean(stream) };
  }

  async dispose() {
    if (this.state === "disposed") return;
    await this.stop("shutdown");
    this.state = "disposed";
    this.previewElement = null;
  }
}
