'use strict';

const { PANEL_IDS } = require('./panel-registry');

const MAX_ROWS = 5;
const MAX_TEXT = 160;
const DEFAULT_STALE_AFTER_MS = 15_000;

function cleanText(value, fallback = '—') {
  if (value === null || value === undefined) return fallback;
  return String(value).replace(/[\\u0000-\\u001f\\u007f]/g, ' ').trim().slice(0, MAX_TEXT) || fallback;
}

function normalizeMetric(metric) {
  if (typeof metric === 'string') return { label: 'STATE', value: cleanText(metric) };
  if (!metric || typeof metric !== 'object') return { label: 'STATE', value: '—' };
  return {
    label: cleanText(metric.label, 'METRIC').toUpperCase().slice(0, 32),
    value: cleanText(metric.value)
  };
}

/**
 * Owns the HUD's bounded, immutable view-state.
 * A panel is only ONLINE when a producer explicitly reports online=true.
 * Missing producers remain UNKNOWN; elapsed freshness becomes STALE.
 */
class HudController {
  constructor(options = {}) {
    this.clock = options.clock || (() => Date.now());
    this.staleAfterMs = Number.isFinite(options.staleAfterMs)
      ? Math.max(1, options.staleAfterMs)
      : DEFAULT_STALE_AFTER_MS;
    this.listeners = new Set();
    this.revision = 0;
    this.state = Object.fromEntries(PANEL_IDS.map(id => [id, Object.freeze({
      id, status: 'UNKNOWN', headline: 'AWAITING TELEMETRY',
      metrics: Object.freeze([]), updatedAt: null, source: 'none'
    })]));
  }

  subscribe(listener) {
    if (typeof listener !== 'function') throw new TypeError('listener must be a function');
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  snapshot(now = this.clock()) {
    const panels = PANEL_IDS.map(id => {
      const panel = this.state[id];
      const ageMs = panel.updatedAt === null ? null : Math.max(0, now - panel.updatedAt);
      const stale = ageMs !== null && ageMs > this.staleAfterMs;
      return Object.freeze({
        ...panel,
        status: stale ? 'STALE' : panel.status,
        ageMs,
        metrics: panel.metrics
      });
    });
    return Object.freeze({ revision: this.revision, generatedAt: now, panels: Object.freeze(panels) });
  }

  update(panelId, payload) {
    if (!PANEL_IDS.includes(panelId)) throw new RangeError(`Unknown HUD panel: ${panelId}`);
    if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
      throw new TypeError('panel payload must be an object');
    }
    const updatedAt = Number.isFinite(payload.updatedAt) ? payload.updatedAt : this.clock();
    const requestedStatus = payload.online === true ? 'ONLINE'
      : payload.online === false ? 'OFFLINE'
      : payload.status === 'DEGRADED' ? 'DEGRADED'
      : 'UNKNOWN';
    const metrics = Array.isArray(payload.metrics)
      ? payload.metrics.slice(0, MAX_ROWS).map(normalizeMetric)
      : [];
    this.state[panelId] = Object.freeze({
      id: panelId,
      status: requestedStatus,
      headline: cleanText(payload.headline, 'NO STATUS REPORTED'),
      metrics: Object.freeze(metrics),
      updatedAt,
      source: cleanText(payload.source, 'unspecified')
    });
    this.revision += 1;
    const view = this.snapshot();
    for (const listener of this.listeners) listener(view);
    return view;
  }

  clear(panelId) {
    if (!PANEL_IDS.includes(panelId)) throw new RangeError(`Unknown HUD panel: ${panelId}`);
    this.state[panelId] = Object.freeze({
      id: panelId, status: 'UNKNOWN', headline: 'AWAITING TELEMETRY',
      metrics: Object.freeze([]), updatedAt: null, source: 'none'
    });
    this.revision += 1;
    const view = this.snapshot();
    for (const listener of this.listeners) listener(view);
    return view;
  }
}

module.exports = { HudController, cleanText, normalizeMetric, DEFAULT_STALE_AFTER_MS };
