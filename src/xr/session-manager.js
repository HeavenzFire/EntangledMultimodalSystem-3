'use strict';

/**
 * Owns the WebXR session lifecycle. Call start() directly from a user gesture.
 */
class XRSessionManager {
  constructor({ navigatorRef = globalThis.navigator, renderer = null, onEvent = null,
    referenceSpaceTypes = ['local-floor', 'local'], optionalFeatures = ['bounded-floor', 'hand-tracking', 'layers'],
    fallback = null } = {}) {
    this.navigator = navigatorRef;
    this.renderer = renderer;
    this.onEvent = typeof onEvent === 'function' ? onEvent : () => {};
    this.referenceSpaceTypes = [...referenceSpaceTypes];
    this.optionalFeatures = [...optionalFeatures];
    this.fallback = fallback;
    this.session = null;
    this.referenceSpace = null;
    this.state = 'idle';
    this._ending = false;
    this._generation = 0;
    this._listeners = [];
  }

  _emit(type, detail = {}) {
    const event = Object.freeze({ type, state: this.state, timestamp: Date.now(), ...detail });
    this.onEvent(event);
    return event;
  }

  async detectSupport(mode = 'immersive-vr') {
    const xr = this.navigator && this.navigator.xr;
    if (!xr || typeof xr.isSessionSupported !== 'function') {
      return { supported: false, reason: 'webxr-unavailable', mode };
    }
    if (globalThis.isSecureContext === false) {
      return { supported: false, reason: 'secure-context-required', mode };
    }
    try {
      const supported = await xr.isSessionSupported(mode);
      return { supported: Boolean(supported), reason: supported ? null : 'mode-unsupported', mode };
    } catch (error) {
      return { supported: false, reason: 'support-query-failed', mode, error };
    }
  }

  async start({ mode = 'immersive-vr', sessionInit = {}, fallbackOnUnsupported = true } = {}) {
    if (this.state === 'disposed') throw new Error('XR manager is disposed');
    if (this.session && this.state === 'active') return this.session;
    if (this.state === 'starting' || this.state === 'ending') {
      throw new Error(`XR lifecycle is busy (${this.state})`);
    }
    const generation = ++this._generation;
    this.state = 'starting';
    this._emit('starting', { mode });

    const support = await this.detectSupport(mode);
    if (generation !== this._generation) throw new Error('XR start superseded');
    if (!support.supported) {
      this.state = 'fallback';
      this._emit('fallback', { mode, reason: support.reason });
      if (fallbackOnUnsupported && this.fallback && typeof this.fallback.activate === 'function') {
        await this.fallback.activate({ reason: support.reason });
      }
      return null;
    }

    let session = null;
    try {
      const requested = Array.isArray(sessionInit.optionalFeatures)
        ? sessionInit.optionalFeatures : this.optionalFeatures;
      const init = {
        ...sessionInit,
        optionalFeatures: [...new Set(requested.filter((feature) => this.optionalFeatures.includes(feature)))],
      };
      session = await this.navigator.xr.requestSession(mode, init);
      if (generation !== this._generation) {
        await session.end();
        throw new Error('XR start superseded');
      }
      this.session = session;
      this._listen(session, 'end', () => this._handleEnded('session-ended'));
      this._listen(session, 'visibilitychange', () => this._emit('visibilitychange', {
        visibilityState: session.visibilityState,
      }));
      this._listen(session, 'inputsourceschange', (event) => this._emit('inputsourceschange', {
        added: event.added || [], removed: event.removed || [],
      }));

      if (this.renderer && this.renderer.xr) {
        this.renderer.xr.enabled = true;
        if (typeof this.renderer.xr.setReferenceSpaceType === 'function') {
          let lastError;
          for (const type of this.referenceSpaceTypes) {
            try { this.renderer.xr.setReferenceSpaceType(type); lastError = null; break; }
            catch (error) { lastError = error; }
          }
          if (lastError) this._emit('reference-space-warning', { error: lastError });
        }
        if (typeof this.renderer.xr.setSession === 'function') await this.renderer.xr.setSession(session);
      }
      this.state = 'active';
      this._emit('session-started', { mode, enabledFeatures: init.optionalFeatures });
      return session;
    } catch (error) {
      if (generation !== this._generation) {
        this._cleanupListeners();
        if (session && typeof session.end === 'function') {
          try { await session.end(); } catch (_) { /* preserve cancellation */ }
        }
        throw error;
      }
      this._cleanupListeners();
      this.session = null;
      if (this.renderer && this.renderer.xr) this.renderer.xr.enabled = false;
      if (session && typeof session.end === 'function') {
        try { await session.end(); } catch (_) { /* preserve the original startup error */ }
      }
      this.state = 'error';
      this._emit('session-error', { mode, error });
      if (fallbackOnUnsupported && this.fallback && typeof this.fallback.activate === 'function') {
        await this.fallback.activate({ reason: 'session-start-failed', error });
      }
      throw error;
    }
  }

  _listen(target, name, handler) {
    target.addEventListener(name, handler);
    this._listeners.push(() => target.removeEventListener(name, handler));
  }

  _cleanupListeners() {
    for (const remove of this._listeners.splice(0)) {
      try { remove(); } catch (_) { /* cleanup is best-effort */ }
    }
  }

  _handleEnded(reason) {
    // The native end event and end()'s finally block can both reach this path.
    if (this._ending || (!this.session && this.state === 'idle')) return;
    this._ending = true;
    this._cleanupListeners();
    this.session = null;
    this.referenceSpace = null;
    if (this.renderer && this.renderer.xr) this.renderer.xr.enabled = false;
    this.state = 'idle';
    this._emit('session-ended', { reason });
    this._ending = false;
  }

  async end(reason = 'application-request') {
    const session = this.session;
    if (!session) {
      if (this.state === 'fallback' && this.fallback && typeof this.fallback.deactivate === 'function') {
        await this.fallback.deactivate();
      }
      this.state = 'idle';
      return;
    }
    this.state = 'ending';
    this._emit('ending', { reason });
    try {
      await session.end();
    } finally {
      this._handleEnded(reason);
    }
  }

  dispose() {
    this._generation += 1;
    this._cleanupListeners();
    const session = this.session;
    this.session = null;
    this.state = 'disposed';
    if (session && typeof session.end === 'function') session.end().catch(() => {});
    if (this.renderer && this.renderer.xr) this.renderer.xr.enabled = false;
    this._emit('disposed');
  }
}

module.exports = { XRSessionManager };
