export class MediaGuardian {
  #stream = null; #state = "idle"; #listeners = new Set(); #generation = 0; #auditHealthy = true; #auditFailures = 0;
  constructor({ mediaDevices = globalThis.navigator?.mediaDevices, onAudit = () => {} } = {}) { this.mediaDevices = mediaDevices; this.onAudit = onAudit; }
  get state() { return this.#state; }
  get activeTracks() { return this.#stream?.getTracks().filter(t => t.readyState !== "ended").length ?? 0; }
  get auditHealthy() { return this.#auditHealthy; }
  get auditFailures() { return this.#auditFailures; }
  subscribe(fn) { this.#listeners.add(fn); return () => this.#listeners.delete(fn); }
  #set(state, detail = {}) {
    this.#state = state;
    const event = { type: "media-lifecycle", state, at: new Date().toISOString(), ...detail };
    try { this.onAudit(event); this.#auditHealthy = true; } catch { this.#auditHealthy = false; this.#auditFailures++; }
    for (const fn of this.#listeners) { try { fn(event); } catch {} }
    return this.#auditHealthy;
  }
  async start({ audio = false, video = true } = {}) {
    if (this.#state === "active" || this.#state === "requesting") throw new Error("Media session already active or requesting");
    if (!audio && !video) throw new TypeError("At least one media kind must be requested");
    if (!this.mediaDevices?.getUserMedia) throw new Error("getUserMedia unavailable");
    const generation = ++this.#generation;
    if (!this.#set("requesting", { audio, video })) throw new Error("Media denied because the security audit sink is unavailable");
    try {
      const stream = await this.mediaDevices.getUserMedia({ audio, video });
      if (generation !== this.#generation) {
        const tracks = stream.getTracks();
        for (const track of tracks) { try { track.stop(); } catch {} }
        const verified = tracks.every(track => track.readyState === "ended");
        try { this.onAudit({ type: "media-lifecycle", state: "late-grant-discarded", trackCount: tracks.length, verified, at: new Date().toISOString() }); } catch { this.#auditHealthy = false; this.#auditFailures++; }
        const error = new Error("Media permission resolved after the request was cancelled"); error.name = "AbortError";
        if (!verified) throw new Error("Late media grant could not be fully stopped");
        throw error;
      }
      this.#stream = stream;
      for (const track of stream.getTracks()) track.addEventListener?.("ended", () => {
        if (!this.activeTracks && this.#state === "active") this.#set("stopped", { reason: "all-tracks-ended" });
      }, { once: true });
      if (!this.#set("active", { audio, video, trackCount: stream.getTracks().length })) {
        for (const track of stream.getTracks()) { try { track.stop(); } catch {} }
        this.#stream = null; this.#state = "error";
        throw new Error("Media stopped because the security audit sink failed");
      }
      return stream;
    } catch (e) {
      if (generation === this.#generation) {
        if (this.#stream) { for (const track of this.#stream.getTracks()) { try { track.stop(); } catch {} } this.#stream = null; }
        this.#set(e?.name === "NotAllowedError" || e?.name === "PermissionDeniedError" ? "denied" : "error", { errorName: e?.name ?? "Error" });
      }
      throw e;
    }
  }
  async stop() {
    if (!this.#stream) {
      const wasRequesting = this.#state === "requesting";
      if (wasRequesting) ++this.#generation;
      this.#set("stopped", { trackCount: 0, verified: true, cancelledRequest: wasRequesting });
      return { stopped: 0, verified: true, cancelledRequest: wasRequesting };
    }
    this.#set("stopping"); const tracks = this.#stream.getTracks();
    for (const t of tracks) { try { t.stop(); } catch {} }
    const remaining = tracks.filter(t => t.readyState !== "ended"); this.#stream = null;
    const verified = remaining.length === 0; this.#set(verified ? "stopped" : "error", { trackCount: tracks.length, remainingTracks: remaining.length, verified });
    if (!verified) throw new Error("Media shutdown could not be verified");
    return { stopped: tracks.length, verified: true };
  }
  async disconnect() { return this.stop(); }
}

[executed on device: ZDH (abdeb9bd-0f47-4f7f-bb39-37b9c1f443b5)]