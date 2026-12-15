'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const { createRuntimeConfig, parseLocalUrl, consensus, inspectRuntime, authorize } = require('./sophia-local-runtime.cjs');
test('Zachary Dakota Hulse identity and local-only defaults are explicit', () => {
  const config = createRuntimeConfig({});
  assert.equal(config.identity, 'Zachary Dakota Hulse');
  assert.equal(config.mode, 'local-only');
  assert.equal(config.permissions.physicalActuation, 'deny');
  assert.equal(config.webmcp.status, 'not_registered');
});
test('non-loopback endpoints are rejected', () => {
  assert.throws(() => parseLocalUrl('http://192.168.1.10:18766/health'), /loopback/);
  assert.throws(() => parseLocalUrl('https://example.com/health'), /loopback/);
});
test('permissions fail closed and require paired grant plus consent', () => {
  assert.equal(authorize('health').allowed, true);
  assert.equal(authorize('deviceBridgeRead').allowed, false);
  assert.equal(authorize('deviceBridgeRead', { pairedGrant: true }).allowed, true);
  assert.equal(authorize('deviceBridgeTask', { pairedGrant: true }).allowed, false);
  assert.equal(authorize('deviceBridgeTask', { pairedGrant: true, explicitConsent: true }).allowed, true);
  assert.equal(authorize('physicalActuation', { userOptIn: true }).allowed, false);
  assert.equal(authorize('webmcpToolRegistration').verdict, 'UNKNOWN');
});
test('ternary consensus is deterministic and fail dominates unknown', () => {
  assert.equal(consensus({ a: { verdict: 'PASS' }, b: { verdict: 'PASS' } }), 'PASS');
  assert.equal(consensus({ a: { verdict: 'PASS' }, b: { verdict: 'UNKNOWN' } }), 'UNKNOWN');
  assert.equal(consensus({ a: { verdict: 'FAIL' }, b: { verdict: 'UNKNOWN' } }), 'FAIL');
  assert.equal(consensus({}), 'UNKNOWN');
});
test('health inspection records down services and non-destructive recovery guidance', async () => {
  const server = http.createServer((req, res) => {
    res.writeHead(200, { 'content-type': 'application/json' });
    res.end(JSON.stringify({ ok: true, service: 'test' }));
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const port = server.address().port;
  const config = { identity: 'Zachary Dakota Hulse', mode: 'local-only', services: {
    brain: { url: 'http://127.0.0.1:' + port + '/health', recovery: 'brain-start.ps1' },
    deviceBridge: { url: 'http://127.0.0.1:1/health', recovery: 'bridge-start.ps1' }
  }};
  try {
    const report = await inspectRuntime(config);
    assert.equal(report.services.brain.verdict, 'PASS');
    assert.equal(report.services.deviceBridge.verdict, 'FAIL');
    assert.equal(report.verdict, 'FAIL');
    assert.match(report.recovery[0].instruction, /do not kill or replace/);
    assert.equal(report.services.webmcp.verdict, 'UNKNOWN');
  } finally { await new Promise(resolve => server.close(resolve)); }
});
test('custom health endpoints must remain loopback-only', () => {
  assert.throws(() => createRuntimeConfig({ SOPHIA_BRAIN_HEALTH_URL: 'http://10.0.0.2:8797/health' }), /loopback/);
});
