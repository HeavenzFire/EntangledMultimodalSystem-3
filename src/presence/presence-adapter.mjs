const MEDIA_KINDS = Object.freeze({
  camera: Object.freeze({ capability: "media.camera", trackKind: "video" }),
  microphone: Object.freeze({ capability: "media.microphone", trackKind: "audio" }),
});

const stopTracks = (stream) => {
  for (const track of stream?.getTracks?.() ?? []) {
    try { track.stop(); } catch { /* continue closing every track */ }
  }
};

const safeState = (stream, expectedKind) => {
  const tracks = stream?.getTracks?.() ?? [];
  const matching = tracks.filter((track) => track.kind === expectedKind);
  return {
    track_count: matching.length,
    live_track_count: matching.filter((track) => track.readyState === "live").length,
  };
};

/**
 * Local-only coordinator for already-acquired camera/microphone streams.
 *
 * It never calls getUserMedia, opens sockets, persists media, or forwards media
 * bytes. Device acquisition belongs to the dedicated Webcam/Voice adapters.
 * The composition root supplies authorization and the canonical event writer.
 */
export class PresenceAdapter {
  constructor() {
    this.spec = Object.freeze({
      id: "presence.adapter",
      version: "1.0.0",
      requires: ["security.authorize", "event.emit"],
      provides: ["presence.lifecycle", "presence.snapshot"],
      consumesEvents: ["consent.revoked"],
      emitsEvents: ["presence.media.state"],
      capabilities: ["media.camera", "media.microphone"],
      dataClasses: ["internal", "private"],
      timeoutMs: 1500,
    });
    this._ctx = null;
    this._streams = new Map();
    this._started = false;
    this._disposed = false;
  }

  async start(ctx) {
    if (this._started) return;
    if (!ctx || typeof ctx.authorize !== "function" || typeof ctx.emit !== "function") {
      throw new TypeError("PresenceAdapter requires authorize and emit host functions");
    }
    this._ctx = ctx;
    this._started = true;
    this._disposed = false;
  }

  async health() {
    if (!this._started || this._disposed) return { status: "failed", detail: "not_started" };
    return {
      status: "healthy",
      active_media_kinds: [...this._streams.keys()],
      media_bytes_retained: false,
      network_access: false,
    };
  }

  async invoke(operation, command) {
    if (!this._started || this._disposed) {
      return { ok: false, decision: 0, reason: "not_ready" };
    }
    if (operation === "attach") return this.attach(command?.payload ?? {});
    if (operation === "detach") return this.detach(command?.payload?.kind, "requested");
    if (operation === "snapshot") return { ok: true, data: await this.snapshot() };
    return { ok: false, decision: 0, reason: "unsupported_operation" };
  }

  async attach({ kind, stream, consentRef, capabilityRef } = {}) {
    const definition = MEDIA_KINDS[kind];
    if (!definition || !stream || typeof stream.getTracks !== "function" ||
        typeof consentRef !== "string" || !consentRef.trim() ||
        typeof capabilityRef !== "string" || !capabilityRef.trim()) {
      stopTracks(stream);
      return { ok: false, decision: 0, reason: "invalid_media_request" };
    }
    if (this._streams.has(kind)) {
      stopTracks(stream);
      return { ok: false, decision: 0, reason: "media_kind_already_attached" };
    }

    const tracks = stream.getTracks();
    if (!tracks.length || tracks.some((track) => track.kind !== definition.trackKind)) {
      stopTracks(stream);
      return { ok: false, decision: 0, reason: "unexpected_track_kind" };
    }

    let authorization;
    try {
      authorization = await this._ctx.authorize({
        capability: definition.capability,
        resource: "session",
        consent_ref: consentRef,
        capability_ref: capabilityRef,
      });
    } catch {
      stopTracks(stream);
      return { ok: false, decision: 0, reason: "authorization_unavailable" };
    }

    // Ternary policy: only +1 ALLOW admits a stream. DENY and ABSTAIN both fail closed.
    if (authorization?.decision !== 1 ||
        authorization?.consent_ref !== consentRef ||
        authorization?.capability_ref !== capabilityRef) {
      stopTracks(stream);
      return {
        ok: false,
        decision: authorization?.decision === -1 ? -1 : 0,
        reason: "authorization_not_granted",
      };
    }

    const record = { stream, consentRef, capabilityRef, trackKind: definition.trackKind };
    this._streams.set(kind, record);
    try {
      await this._emit(kind, record, "active");
    } catch {
      this._streams.delete(kind);
      stopTracks(stream);
      return { ok: false, decision: 0, reason: "event_commit_unavailable" };
    }
    return { ok: true, decision: 1, kind, ...safeState(stream, definition.trackKind) };
  }

  async detach(kind, reason = "requested") {
    const record = this._streams.get(kind);
    if (!record) return { ok: true, detached: false, kind };
    this._streams.delete(kind);
    stopTracks(record.stream);
    await this._emit(kind, record, "stopped", reason);
    return {
      ok: true,
      detached: true,
      kind,
      ...safeState(record.stream, record.trackKind),
    };
  }

  async onEvent(event) {
    if (event?.type !== "consent.revoked") return { ok: true, ignored: true };
    const consentRef = event?.payload?.consent_ref;
    if (typeof consentRef !== "string" || !consentRef) {
      return { ok: false, decision: 0, reason: "revocation_missing_consent_ref" };
    }
    const matchingKinds = [...this._streams.entries()]
      .filter(([, record]) => record.consentRef === consentRef)
      .map(([kind]) => kind);
    for (const kind of matchingKinds) await this.detach(kind, "consent_revoked");
    return { ok: true, revoked_kinds: matchingKinds };
  }

  async snapshot() {
    return Object.freeze({
      status: this._started && !this._disposed ? "ready" : "stopped",
      media: [...this._streams.entries()].map(([kind, record]) => ({
        kind,
        state: "active",
        consent_ref: record.consentRef,
        capability_ref: record.capabilityRef,
        ...safeState(record.stream, record.trackKind),
      })),
      media_bytes_retained: false,
    });
  }

  async _emit(kind, record, state, reason) {
    // Host emit() must construct/validate a complete heavenzfire.event.v1 envelope.
    await this._ctx.emit("presence.media.state", {
      kind,
      state,
      reason,
      consent_ref: record.consentRef,
      capability_ref: record.capabilityRef,
      ...safeState(record.stream, record.trackKind),
    }, {
      aggregate: { type: "session", id: this._ctx.sessionId ?? "local-session" },
      classification: "private",
      consent_refs: [record.consentRef],
      capability_refs: [record.capabilityRef],
    });
  }

  async stop(reason = "shutdown") {
    if (this._disposed) return;
    const kinds = [...this._streams.keys()];
    const failures = [];
    for (const kind of kinds) {
      try { await this.detach(kind, reason); }
      catch { failures.push(kind); }
    }
    // A failed event append must never prevent best-effort device shutdown.
    for (const kind of [...this._streams.keys()]) {
      const record = this._streams.get(kind);
      this._streams.delete(kind);
      stopTracks(record.stream);
    }
    this._disposed = true;
    this._started = false;
    this._ctx = null;
    if (failures.length) return { ok: false, reason: "event_commit_failed_after_shutdown", failed_events: failures };
  }
}
