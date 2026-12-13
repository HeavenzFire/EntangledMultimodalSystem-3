'use strict';

const { HudController } = require('../src/hud/hud-controller');
const { PANEL_IDS } = require('../src/hud/panel-registry');

describe('HudController', () => {
  test('registers all six requested diegetic domains as UNKNOWN, not falsely online', () => {
    const hud = new HudController({ clock: () => 1000 });
    const snapshot = hud.snapshot();
    expect(snapshot.panels.map(panel => panel.id)).toEqual([
      'unified-field', 'elysium-gateway', 'aegis', 'peerlink', 'pantheon', 'archive'
    ]);
    expect(snapshot.panels.every(panel => panel.status === 'UNKNOWN')).toBe(true);
    expect(PANEL_IDS).toHaveLength(6);
  });

  test('accepts bounded telemetry and emits a monotonic revision', () => {
    let now = 1000;
    const hud = new HudController({ clock: () => now });
    const seen = [];
    hud.subscribe(snapshot => seen.push(snapshot.revision));
    const first = hud.update('peerlink', {
      online: true, headline: '1 peer connected',
      metrics: [{ label: 'PEERS', value: 1 }, { label: 'QUEUE', value: 0 }],
      source: 'peerlink-health'
    });
    now = 1100;
    const second = hud.update('aegis', { online: false, headline: 'Policy gate closed' });
    expect(first.revision).toBe(1);
    expect(second.revision).toBe(2);
    expect(seen).toEqual([1, 2]);
    expect(second.panels.find(panel => panel.id === 'peerlink').status).toBe('ONLINE');
    expect(second.panels.find(panel => panel.id === 'aegis').status).toBe('OFFLINE');
  });

  test('marks telemetry stale based on the injected clock', () => {
    let now = 10_000;
    const hud = new HudController({ clock: () => now, staleAfterMs: 500 });
    hud.update('archive', { online: true, headline: 'Ledger synchronized' });
    now += 501;
    expect(hud.snapshot().panels.find(panel => panel.id === 'archive').status).toBe('STALE');
  });

  test('rejects unknown panel IDs and malformed payloads', () => {
    const hud = new HudController();
    expect(() => hud.update('reactor', { online: true })).toThrow(RangeError);
    expect(() => hud.update('aegis', null)).toThrow(TypeError);
  });

  test('sanitizes control characters and caps metric rows', () => {
    const hud = new HudController({ clock: () => 1 });
    const metrics = Array.from({ length: 9 }, (_, i) => ({ label: `M${i}`, value: `V${i}\\n` }));
    hud.update('unified-field', { headline: 'Fabric\\u0000ready', metrics });
    const panel = hud.snapshot().panels.find(p => p.id === 'unified-field');
    expect(panel.headline).toBe('Fabric ready');
    expect(panel.metrics).toHaveLength(5);
    expect(panel.metrics[0].value).toBe('V0');
  });

  test('clear returns a panel to explicit UNKNOWN state', () => {
    const hud = new HudController({ clock: () => 1 });
    hud.update('pantheon', { online: true });
    const snapshot = hud.clear('pantheon');
    const panel = snapshot.panels.find(p => p.id === 'pantheon');
    expect(panel.status).toBe('UNKNOWN');
    expect(panel.updatedAt).toBeNull();
  });
});
