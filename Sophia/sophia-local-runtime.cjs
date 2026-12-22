'use strict';
const http = require('node:http');
const https = require('node:https');
const IDENTITY = 'Zachary Dakota Hulse';
const DEFAULTS = Object.freeze({
  brain: { url: 'http://127.0.0.1:8797/api/health', recovery: 'Sophia/Launch-Sophia-Lightweight.ps1' },
  avatar: { url: 'http://127.0.0.1:8799/health', recovery: 'AvatarBody/avatar-body-server.cjs (inspect launch procedure)' },
  deviceBridge: { url: 'http://127.0.0.1:18766/health', recovery: 'DeviceBridge/Start-DeviceBridge.ps1' }
});
function isLoopback(hostname) {
  const host = String(hostname || '').toLowerCase().replace(/^\[|\]$/g, '');
  return host === 'localhost' || host === '::1' || host.startsWith('127.');
}
function parseLocalUrl(value) {
  const url = new URL(value);
  if (!['http:', 'https:'].includes(url.protocol) || !isLoopback(url.hostname)) throw new Error('Sophia local runtime accepts loopback HTTP(S) endpoints only.');
  return url;
}
function createRuntimeConfig(env = process.env) {
  const services = {};
  for (const [name, fallback] of Object.entries(DEFAULTS)) {
    const key = 'SOPHIA_' + name.replace(/[A-Z]/g, c => '_' + c).toUpperCase() + '_HEALTH_URL';
    services[name] = { url: parseLocalUrl(env[key] || fallback.url).toString(), recovery: fallback.recovery };
  }
  return Object.freeze({
    identity: IDENTITY, mode: 'local-only', services: Object.freeze(services),
    webmcp: Object.freeze({ status: 'not_registered', registrationOwner: 'browser document.modelContext' }),
    permissions: Object.freeze({
      health: 'allow', projectAtlasRead: 'allow', deviceBridgeRead: 'require-paired-grant',
      deviceBridgeTask: 'deny-until-explicit-consent', webmcpToolRegistration: 'browser-owned-explicit-registration',
      camera: 'deny-until-user-opt-in', microphone: 'deny-until-user-opt-in', physicalActuation: 'deny'
    })
  });
}
function requestHealth(endpoint, timeoutMs = 1200) {
  const url = parseLocalUrl(endpoint);
  const transport = url.protocol === 'https:' ? https : http;
  return new Promise(resolve => {
    const req = transport.get(url, { headers: { accept: 'application/json' } }, res => {
      let body = '';
      res.setEncoding('utf8');
      res.on('data', chunk => { body += chunk.slice(0, 8192 - body.length); });
      res.on('end', () => {
        let payload = null;
        try { payload = JSON.parse(body); } catch {}
        const pass = res.statusCode >= 200 && res.statusCode < 300 && payload?.ok === true;
        resolve({ verdict: pass ? 'PASS' : 'FAIL', statusCode: res.statusCode, ok: pass, payload: payload && { service: payload.service || null, mode: payload.mode || null } });
      });
    });
    req.setTimeout(timeoutMs, () => req.destroy(new Error('health_timeout')));
    req.on('error', error => resolve({ verdict: 'FAIL', ok: false, error: error.message }));
  });
}
function consensus(results) {
  const verdicts = Object.values(results).map(item => item.verdict);
  if (verdicts.includes('FAIL')) return 'FAIL';
  if (!verdicts.length || verdicts.includes('UNKNOWN')) return 'UNKNOWN';
  return 'PASS';
}
async function inspectRuntime(config = createRuntimeConfig(), probe = requestHealth) {
  const results = {};
  for (const [name, service] of Object.entries(config.services)) results[name] = await probe(service.url);
  results.webmcp = { verdict: 'UNKNOWN', reason: 'Verify registration and secure-context state in the owning browser document.' };
  return {
    identity: config.identity, mode: config.mode, verdict: consensus(results), services: results,
    recovery: Object.entries(config.services).filter(([name]) => results[name].verdict !== 'PASS')
      .map(([name, service]) => ({ service: name, instruction: 'Inspect ' + service.recovery + '; do not kill or replace an unknown process.' }))
  };
}
function authorize(capability, context = {}) {
  if (capability === 'health' || capability === 'projectAtlasRead') return { verdict: 'PASS', allowed: true, reason: 'read-only local capability' };
  if (capability === 'deviceBridgeRead') return context.pairedGrant === true
    ? { verdict: 'PASS', allowed: true, reason: 'paired grant supplied by caller' }
    : { verdict: 'FAIL', allowed: false, reason: 'DeviceBridge paired grant required' };
  if (capability === 'deviceBridgeTask') return context.explicitConsent === true && context.pairedGrant === true
    ? { verdict: 'PASS', allowed: true, reason: 'consent and paired grant supplied' }
    : { verdict: 'FAIL', allowed: false, reason: 'explicit consent and paired grant required' };
  if (capability === 'webmcpToolRegistration') return { verdict: 'UNKNOWN', allowed: false, reason: 'registration belongs to the browser document and must be verified there' };
  if (capability === 'camera' || capability === 'microphone') return context.userOptIn === true
    ? { verdict: 'PASS', allowed: true, reason: 'explicit user opt-in supplied' }
    : { verdict: 'FAIL', allowed: false, reason: 'user opt-in required' };
  return { verdict: 'FAIL', allowed: false, reason: 'capability is not granted; physical actuation and unknown capabilities remain denied' };
}
module.exports = { IDENTITY, DEFAULTS, isLoopback, parseLocalUrl, createRuntimeConfig, requestHealth, consensus, inspectRuntime, authorize };
