/**
 * Attach a read-only HUD projection to a host-validated heavenzfire.event.v1 bus.
 * The host must register eventType and authorize its producer before publication.
 */
export function attachHudEventProjection({ bus, controller, eventType = 'hud.panel.updated' }) {
  if (!bus || typeof bus.subscribe !== 'function') throw new TypeError('validated event bus is required');
  if (!controller || typeof controller.update !== 'function') throw new TypeError('HUD controller is required');
  if (typeof eventType !== 'string' || !eventType.trim()) throw new TypeError('eventType is required');
  const unsubscribe = bus.subscribe(eventType, event => {
    const payload = event && event.payload;
    if (!payload || typeof payload !== 'object' || Array.isArray(payload)) return;
    const panelId = payload.panel_id;
    if (typeof panelId !== 'string') return;
    const online = typeof payload.online === 'boolean' ? payload.online : undefined;
    const status = payload.status === 'DEGRADED' ? 'DEGRADED' : undefined;
    const updatedAt = typeof event.occurred_at === 'string' ? Date.parse(event.occurred_at) : undefined;
    controller.update(panelId, {
      online, status, headline: payload.headline, metrics: payload.metrics,
      source: event.producer && event.producer.component_id || 'event-bus',
      ...(Number.isFinite(updatedAt) && updatedAt >= 0 ? { updatedAt } : {})
    });
  });
  return typeof unsubscribe === 'function' ? unsubscribe : () => {};
}
