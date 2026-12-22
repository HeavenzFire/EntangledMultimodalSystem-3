'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { generateKeyPairSync } = require('node:crypto');
const { PluginHost, PluginSecurityError } = require('../src/plugins/index.cjs');
const { signManifest } = require('../src/plugins/manifest.cjs');

const { publicKey, privateKey } = generateKeyPairSync('ed25519');
const manifest = () => ({ id: 'org.example.weather', version: '1.0.0', entrypoint: 'dist/index.cjs', artifactSha256: 'a'.repeat(64), capabilities: ['network:https'], quotas: { cpuMs: 500, memoryMb: 64, wallTimeMs: 80 } });
const executor = { isolationLevel: 'os', enforces: ['cpuMs', 'memoryMb', 'wallTimeMs'], async execute({ input }) { return { echo: input }; } };
const makeHost = (opts = {}) => new PluginHost({ trustedKeys: { release: publicKey }, grants: { 'org.example.weather': ['network:https'] }, executor, ...opts });
const envelope = (m = manifest()) => ({ manifest: m, keyId: 'release', signature: signManifest(m, privateKey) });

test('accepts a trusted Ed25519 manifest and invokes through the executor contract', async () => {
  const host = makeHost(); host.install(envelope());
  assert.deepEqual(await host.invoke('org.example.weather', { ok: true }), { echo: { ok: true } });
});
test('rejects tampered manifests and unknown signing keys', () => {
  const host = makeHost(); const tampered = envelope(); tampered.manifest.entrypoint = 'evil.cjs';
  assert.throws(() => host.install(tampered), { code: 'BAD_SIGNATURE' });
  assert.throws(() => host.install({ ...envelope(), keyId: 'unknown' }), { code: 'BAD_SIGNATURE' });
});
test('rejects path traversal, absolute paths, module URLs, missing artifact digest, malformed capabilities and excessive quotas', () => {
  const host = makeHost();
  for (const patch of [
    { entrypoint: '../escape.cjs' }, { entrypoint: '/tmp/escape.cjs' },
    { entrypoint: 'C:/Windows/System32/payload.cjs' }, { entrypoint: 'node:child_process' },
    { artifactSha256: undefined }, { capabilities: ['filesystem:*'] },
    { capabilities: ['network:*'] }, { quotas: { cpuMs: 999999, memoryMb: 64, wallTimeMs: 80 } }
  ]) assert.throws(() => host.install(envelope({ ...manifest(), ...patch })), PluginSecurityError);
});
test('fails closed without an OS isolation executor enforcing all resource quotas', () => {
  assert.throws(() => new PluginHost({ trustedKeys: {}, executor: { isolationLevel: 'vm', enforces: [] } }), { code: 'UNSAFE_EXECUTOR' });
});
test('denies ungranted capabilities and applies revocation to subsequent invocations', async () => {
  assert.throws(() => makeHost({ grants: { 'org.example.weather': [] } }).install(envelope()), { code: 'CAPABILITY_DENIED' });
  const host = makeHost(); host.install(envelope()); host.revoke('org.example.weather', 'network:https');
  await assert.rejects(host.invoke('org.example.weather', {}), { code: 'CAPABILITY_DENIED' });
});
test('enforces input and output byte quotas', async () => {
  const inputHost = makeHost({ limits: { maxInputBytes: 4 } }); inputHost.install(envelope());
  await assert.rejects(inputHost.invoke('org.example.weather', 'too long'), { code: 'INPUT_QUOTA' });
  const outputHost = makeHost({ limits: { maxOutputBytes: 2 } }); outputHost.install(envelope());
  await assert.rejects(outputHost.invoke('org.example.weather', {}), { code: 'OUTPUT_QUOTA' });
});
test('keeps concurrency occupied until a timed-out executor actually exits', async () => {
  let finish;
  const host = makeHost({ limits: { maxConcurrent: 1 }, executor: { ...executor, execute: () => new Promise(resolve => { finish = resolve; }) } });
  host.install(envelope()); const first = host.invoke('org.example.weather', {}); await Promise.resolve();
  await assert.rejects(host.invoke('org.example.weather', {}), { code: 'CONCURRENCY_QUOTA' });
  finish('done'); await first; assert.equal(host.active, 0);
});
test('signals abort at the wall-time deadline and retains the slot until executor exit', async () => {
  let aborted = false; let finish;
  const host = makeHost({ executor: { ...executor, execute({ signal }) {
    signal.addEventListener('abort', () => { aborted = true; });
    return new Promise(resolve => { finish = resolve; });
  } } });
  host.install(envelope());
  await assert.rejects(host.invoke('org.example.weather', {}), { code: 'WALL_TIME_QUOTA' });
  assert.equal(aborted, true); assert.equal(host.active, 1);
  finish('terminated'); await new Promise(resolve => setImmediate(resolve)); assert.equal(host.active, 0);
});
