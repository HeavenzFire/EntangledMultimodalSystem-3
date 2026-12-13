'use strict';

const { PANEL_DEFINITIONS } = require('./panel-registry');

const STATUS_COLORS = Object.freeze({
  ONLINE: '#63e6be', OFFLINE: '#ff6b6b', DEGRADED: '#ffd166',
  STALE: '#ff9f43', UNKNOWN: '#9aa8b5'
});

function makePanelTexture(THREE, panel, state, width = 640, height = 420) {
  if (typeof document === 'undefined') {
    throw new Error('DiegeticHud requires a browser canvas; use HudController in non-DOM tests.');
  }
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('2D canvas context unavailable');
  ctx.fillStyle = 'rgba(5, 13, 24, 0.94)';
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = panel.accent;
  ctx.lineWidth = 5;
  ctx.strokeRect(3, 3, width - 6, height - 6);
  ctx.fillStyle = panel.accent;
  ctx.font = 'bold 29px ui-monospace, monospace';
  ctx.fillText(panel.title, 28, 54);
  ctx.fillStyle = '#91a5b7';
  ctx.font = '18px ui-monospace, monospace';
  ctx.fillText(panel.subtitle, 29, 84);
  ctx.fillStyle = STATUS_COLORS[state.status] || STATUS_COLORS.UNKNOWN;
  ctx.font = 'bold 22px ui-monospace, monospace';
  ctx.fillText(state.status, 28, 137);
  ctx.fillStyle = '#edf6ff';
  ctx.font = '21px ui-monospace, monospace';
  ctx.fillText(state.headline.slice(0, 48), 28, 181);
  ctx.fillStyle = '#b8c8d8';
  ctx.font = '18px ui-monospace, monospace';
  state.metrics.slice(0, 5).forEach((metric, index) => {
    const y = 235 + index * 34;
    ctx.fillText(metric.label.slice(0, 22), 30, y);
    ctx.textAlign = 'right';
    ctx.fillText(metric.value.slice(0, 28), width - 28, y);
    ctx.textAlign = 'left';
  });
  ctx.fillStyle = '#6f8498';
  ctx.font = '14px ui-monospace, monospace';
  ctx.fillText(state.updatedAt === null ? 'NO SOURCE DATA' : `SOURCE: ${state.source}`, 28, height - 24);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  return texture;
}

/**
 * Adds six physical panels to a Three.js scene.
 * Panels are mounted in-world (not screen-space overlays) and face the room origin.
 */
class DiegeticHud {
  constructor(THREE, scene, controller, options = {}) {
    if (!THREE || !scene || !controller) throw new TypeError('THREE, scene and controller are required');
    this.THREE = THREE;
    this.scene = scene;
    this.controller = controller;
    this.width = options.width || 0.94;
    this.height = options.height || 0.62;
    this.group = new THREE.Group();
    this.group.name = 'HeavenzFire.DiegeticHUD';
    this.meshes = new Map();
    this.unsubscribe = null;
    this.disposed = false;
    this.build();
    this.scene.add(this.group);
    this.unsubscribe = this.controller.subscribe(snapshot => this.render(snapshot));
    this.render(this.controller.snapshot());
  }

  build() {
    const { THREE } = this;
    for (const definition of PANEL_DEFINITIONS) {
      const initial = this.controller.snapshot().panels.find(p => p.id === definition.id);
      const texture = makePanelTexture(THREE, definition, initial);
      const material = new THREE.MeshBasicMaterial({
        map: texture, transparent: true, side: THREE.DoubleSide,
        depthWrite: false, toneMapped: false
      });
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(this.width, this.height), material);
      mesh.name = `HUD:${definition.id}`;
      mesh.position.set(...definition.anchor);
      mesh.lookAt(0, 1.35, 0);
      mesh.userData.panelId = definition.id;
      this.group.add(mesh);
      this.meshes.set(definition.id, { mesh, definition });
    }
  }

  render(snapshot) {
    if (this.disposed) return;
    for (const state of snapshot.panels) {
      const entry = this.meshes.get(state.id);
      if (!entry) continue;
      const texture = makePanelTexture(this.THREE, entry.definition, state);
      const old = entry.mesh.material.map;
      entry.mesh.material.map = texture;
      entry.mesh.material.needsUpdate = true;
      if (old) old.dispose();
    }
  }

  /** Call from the room render loop so freshness transitions to STALE without new telemetry. */
  refresh() {
    if (!this.disposed) this.render(this.controller.snapshot());
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    if (this.unsubscribe) this.unsubscribe();
    for (const { mesh } of this.meshes.values()) {
      mesh.geometry.dispose();
      if (mesh.material.map) mesh.material.map.dispose();
      mesh.material.dispose();
    }
    this.meshes.clear();
    this.scene.remove(this.group);
  }
}

module.exports = { DiegeticHud, STATUS_COLORS };
