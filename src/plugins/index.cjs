'use strict';

const { createHash } = require('node:crypto');
const { canonicalizeManifest, verifyManifest } = require('./manifest.cjs');
const { PluginSecurityError } = require('./errors.cjs');
const { validatePolicy, authorizeCapabilities } = require('./policy.cjs');

class PluginHost {
  constructor({ trustedKeys, grants = {}, executor, limits = {}, audit = () => {} }) {
    if (!executor || executor.isolationLevel !== 'os' || !Array.isArray(executor.enforces) ||
        !['cpuMs', 'memoryMb', 'wallTimeMs'].every(x => executor.enforces.includes(x))) {
      throw new PluginSecurityError('UNSAFE_EXECUTOR', 'An OS-isolation executor contract enforcing CPU, memory and wall-time quotas is required.');
    }
    this.trustedKeys = trustedKeys || {};
    this.grants = grants;
    this.executor = executor;
    this.limits = { maxInputBytes: 256 * 1024, maxOutputBytes: 256 * 1024, maxConcurrent: 4,
      maxCpuMs: 2_000, maxMemoryMb: 128, maxWallTimeMs: 5_000, ...limits };
    this.audit = audit;
    this.plugins = new Map();
    this.active = 0;
  }

  install(envelope) {
    const { manifest, signature, keyId } = envelope || {};
    if (!manifest || typeof signature !== 'string' || typeof keyId !== 'string') throw new PluginSecurityError('BAD_ENVELOPE', 'Signed manifest envelope is incomplete.');
    const publicKey = this.trustedKeys[keyId];
    if (!publicKey || !verifyManifest(manifest, signature, publicKey)) throw new PluginSecurityError('BAD_SIGNATURE', 'Manifest signature is not trusted or does not match its contents.');
    const policy = validatePolicy(manifest, this.limits);
    authorizeCapabilities(manifest.capabilities, this.grants[manifest.id] || []);
    const digest = createHash('sha256').update(canonicalizeManifest(manifest)).digest('hex');
    this.plugins.set(manifest.id, Object.freeze({ manifest: structuredClone(manifest), digest, policy }));
    this.audit({ event: 'plugin.installed', pluginId: manifest.id, digest, artifactSha256: manifest.artifactSha256 });
    return { id: manifest.id, digest, artifactSha256: manifest.artifactSha256 };
  }

  async invoke(pluginId, input) {
    const record = this.plugins.get(pluginId);
    if (!record) throw new PluginSecurityError('NOT_INSTALLED', 'Plugin is not installed.');
    const bytes = Buffer.byteLength(JSON.stringify(input ?? null));
    if (bytes > this.limits.maxInputBytes) throw new PluginSecurityError('INPUT_QUOTA', 'Input exceeds the configured byte quota.');
    if (this.active >= this.limits.maxConcurrent) throw new PluginSecurityError('CONCURRENCY_QUOTA', 'Concurrent plugin quota exceeded.');
    authorizeCapabilities(record.manifest.capabilities, this.grants[pluginId] || []);
    this.active++;
    const controller = new AbortController();
    let rejectTimeout;
    const timeout = new Promise((_, reject) => { rejectTimeout = reject; });
    const execution = Promise.resolve().then(() => this.executor.execute({
      pluginId, entrypoint: record.manifest.entrypoint, artifactSha256: record.manifest.artifactSha256,
      input, capabilities: [...record.manifest.capabilities], quotas: { ...record.policy }, signal: controller.signal
    }));
    // Keep the concurrency slot occupied until the executor confirms termination,
    // even if the caller has already received a timeout error.
    execution.then(() => { this.active--; }, () => { this.active--; });
    const timer = setTimeout(() => {
      const error = new PluginSecurityError('WALL_TIME_QUOTA', 'Plugin exceeded its wall-time quota.');
      controller.abort(error);
      rejectTimeout(error);
    }, record.policy.wallTimeMs);
    try {
      const result = await Promise.race([execution, timeout]);
      const outputBytes = Buffer.byteLength(JSON.stringify(result ?? null));
      if (outputBytes > this.limits.maxOutputBytes) throw new PluginSecurityError('OUTPUT_QUOTA', 'Output exceeds the configured byte quota.');
      this.audit({ event: 'plugin.invoked', pluginId, digest: record.digest, inputBytes: bytes, outputBytes });
      return result;
    } catch (error) {
      this.audit({ event: 'plugin.failed', pluginId, code: error.code || 'EXECUTION_FAILED' });
      throw error;
    } finally { clearTimeout(timer); }
  }

  revoke(pluginId, capability) {
    const current = new Set(this.grants[pluginId] || []);
    current.delete(capability);
    this.grants[pluginId] = [...current];
    this.audit({ event: 'plugin.capability_revoked', pluginId, capability });
  }
}

module.exports = { PluginHost, PluginSecurityError };
