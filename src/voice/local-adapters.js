"use strict";

/**
 * Strict adapter boundary. Engines are injected by the host application and must
 * execute locally. Remote endpoints are rejected rather than silently used.
 */
function assertLocalAdapter(adapter, label) {
  if (!adapter || adapter.local !== true || typeof adapter.start !== "function") {
    throw new TypeError(`${label} must implement { local: true, start(...) }`);
  }
  if (adapter.endpoint && !/^(https?:\/\/)?(localhost|127\.0\.0\.1|\[::1\])(:\d+)?(\/|$)/i.test(adapter.endpoint)) {
    throw new Error(`${label} endpoint must be loopback-only`);
  }
  return adapter;
}

class LocalSpeechInput {
  constructor(adapter) {
    this.adapter = assertLocalAdapter(adapter, "Speech input");
    this.local = true;
    this.endpoint = this.adapter.endpoint;
  }
  start(options) { return this.adapter.start(options); }
  stop() { return this.adapter.stop?.(); }
}
class LocalSpeechOutput {
  constructor(adapter) {
    this.adapter = assertLocalAdapter(adapter, "Speech output");
    this.local = true;
    this.endpoint = this.adapter.endpoint;
  }
  start(text, options) { return this.adapter.start({ text, ...options }); }
  stop() { return this.adapter.stop?.(); }
}
module.exports = { assertLocalAdapter, LocalSpeechInput, LocalSpeechOutput };
