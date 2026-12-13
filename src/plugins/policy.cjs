'use strict';
const { PluginSecurityError } = require('./errors.cjs');
const ID = /^[a-z0-9][a-z0-9._-]{1,63}$/;
const CAPABILITY = /^[a-z][a-z0-9]*(?::[a-z][a-z0-9._-]*){1,3}$/;
function validatePolicy(manifest, limits) {
  if (!manifest || typeof manifest !== 'object' || !ID.test(manifest.id || '')) throw new PluginSecurityError('BAD_MANIFEST', 'Invalid plugin identifier.');
  if (typeof manifest.version !== 'string' || !/^\d+\.\d+\.\d+$/.test(manifest.version)) throw new PluginSecurityError('BAD_MANIFEST', 'Version must be strict semver.');
  if (typeof manifest.entrypoint !== 'string' || !/^([a-zA-Z0-9_-]+\/)*[a-zA-Z0-9_-]+\.(cjs|mjs|js)$/.test(manifest.entrypoint) || manifest.entrypoint.split('/').includes('..')) throw new PluginSecurityError('BAD_MANIFEST', 'Entrypoint must be a relative code path without traversal.');
  if (typeof manifest.artifactSha256 !== 'string' || !/^[a-f0-9]{64}$/.test(manifest.artifactSha256)) throw new PluginSecurityError('BAD_MANIFEST', 'A lowercase SHA-256 digest of the plugin artifact is required.');
  if (!Array.isArray(manifest.capabilities) || new Set(manifest.capabilities).size !== manifest.capabilities.length || manifest.capabilities.some(c => typeof c !== 'string' || !CAPABILITY.test(c))) throw new PluginSecurityError('BAD_MANIFEST', 'Capabilities must be unique, well-formed identifiers.');
  const q = manifest.quotas || {}; const policy = {};
  for (const key of ['cpuMs', 'memoryMb', 'wallTimeMs']) {
    const ceiling = limits[key === 'cpuMs' ? 'maxCpuMs' : key === 'memoryMb' ? 'maxMemoryMb' : 'maxWallTimeMs'];
    if (!Number.isSafeInteger(q[key]) || q[key] < 1 || q[key] > ceiling) throw new PluginSecurityError('BAD_QUOTA', \`Invalid or excessive \${key} quota.\`);
    policy[key] = q[key];
  }
  return Object.freeze(policy);
}
function authorizeCapabilities(requested, granted) {
  const set = new Set(granted); const denied = requested.filter(c => !set.has(c));
  if (denied.length) throw new PluginSecurityError('CAPABILITY_DENIED', \`Unapproved capabilities: \${denied.join(', ')}\`);
}
module.exports = { validatePolicy, authorizeCapabilities };
