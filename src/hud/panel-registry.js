'use strict';

/**
 * Canonical diegetic HUD surface definitions.
 * These are presentation contracts, not claims that the named subsystem is online.
 */
const PANEL_DEFINITIONS = Object.freeze([
  { id: 'unified-field', title: 'UNIFIED FIELD', subtitle: 'SYSTEM FABRIC', accent: '#75d6ff', anchor: [-2.65, 1.45, -3.2] },
  { id: 'elysium-gateway', title: 'ELYSIUM GATEWAY', subtitle: 'ROUTES / ACCESS', accent: '#a8e6cf', anchor: [-1.58, 1.45, -3.2] },
  { id: 'aegis', title: 'AEGIS', subtitle: 'POLICY / SAFETY', accent: '#ffb86b', anchor: [-0.51, 1.45, -3.2] },
  { id: 'peerlink', title: 'PEERLINK', subtitle: 'PEERS / TRANSPORT', accent: '#b9a0ff', anchor: [0.56, 1.45, -3.2] },
  { id: 'pantheon', title: 'PANTHEON', subtitle: 'AGENTS / ROLES', accent: '#f2a7cf', anchor: [1.63, 1.45, -3.2] },
  { id: 'archive', title: 'ARCHIVE', subtitle: 'EVENTS / PROVENANCE', accent: '#d7e0e8', anchor: [2.70, 1.45, -3.2] }
]);

const PANEL_IDS = Object.freeze(PANEL_DEFINITIONS.map(({ id }) => id));

module.exports = { PANEL_DEFINITIONS, PANEL_IDS };
