'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const { createStreamingServer, normalizeState, normalizeMusic } = require('./server.cjs');

async function withServer(fn, options = {}) {
  const app = createStreamingServer({ token: 'test-control-token-0123456789abcdef', ...options });
  await new Promise(resolve => app.server.listen(0, '127.0.0.1', resolve));
  const address = app.server.address();
  try { await fn('http://127.0.0.1:' + address.port, app); }
  finally { await new Promise(resolve => app.server.close(resolve)); }
}
function request(url, { method = 'GET', headers = {}, body } = {}) {
  return new Promise((resolve, reject) => {
    const target = new URL(url);
    const req = http.request({ hostname: target.hostname, port: target.port, path: target.pathname, method, headers }, res => {
      const chunks = [];
      res.on('data', c => chunks.push(c));
      res.on('end', () => resolve({ status: res.statusCode, headers: res.headers, body: Buffer.concat(chunks).toString() }));
    });
    req.on('error', reject);
    if (body) req.write(body);
    req.end();
  });
}

test('strict mode emits only room title, status, mode and timestamp', () => {
  const state = normalizeState({ roomTitle: ' Room ', status: 'LIVE', scene: 'Desktop', viewerCount: 999, music: { title: 'Secret', rightsStatus: 'licensed' }, email: 'private@example.test' }, 'strict');
  assert.equal(state.roomTitle, 'Room');
  assert.equal(state.scene, undefined);
  assert.equal(state.viewerCount, undefined);
  assert.equal(state.music, undefined);
  assert.equal(JSON.stringify(state).includes('private@example.test'), false);
});

test('unverified and blocked music metadata is never exposed', () => {
  for (const rightsStatus of ['unknown', 'blocked', 'invalid']) {
    const music = normalizeMusic({ title: 'Do not display', artist: 'Unknown', rightsStatus });
    assert.equal(music.visible, false);
    assert.equal(music.title, undefined);
  }
});

test('approved music metadata is allowlisted and bounded', () => {
  const music = normalizeMusic({ title: 'A'.repeat(200), artist: 'Artist', rightsStatus: 'licensed', url: 'https://tracker.invalid' });
  assert.equal(music.visible, true);
  assert.equal(music.title.length, 100);
  assert.equal(music.url, undefined);
});

test('privacy modes are explicit and reject unknown values', () => {
  assert.throws(() => normalizeState({}, 'unredacted'), /unsupported privacy mode/);
  const full = normalizeState({ category: 'Talk', startedAt: '2026-12-13T00:00:00Z', privateNotes: 'secret' }, 'full');
  assert.equal(full.category, 'Talk');
  assert.equal(full.privateNotes, undefined);
});

test('control API is fail-closed without token and rejects bad credentials', async () => {
  const app = createStreamingServer({ token: '' });
  await new Promise(resolve => app.server.listen(0, '127.0.0.1', resolve));
  const port = app.server.address().port;
  try {
    const disabled = await request('http://127.0.0.1:' + port + '/v1/state', { method: 'POST', body: '{}' });
    assert.equal(disabled.status, 503);
  } finally { await new Promise(resolve => app.server.close(resolve)); }
  await withServer(async base => {
    const denied = await request(base + '/v1/state', { method: 'POST', headers: { 'content-type': 'application/json', authorization: 'Bearer wrong' }, body: '{}' });
    assert.equal(denied.status, 401);
  });
});

test('authenticated control updates publish only redacted state', async () => {
  await withServer(async (base, app) => {
    const response = await request(base + '/v1/state', {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: 'Bearer test-control-token-0123456789abcdef' },
      body: JSON.stringify({ privacyMode: 'balanced', roomTitle: 'Launch', scene: 'Main', viewerCount: 42, music: { title: 'Track', artist: 'Artist', rightsStatus: 'unknown' }, streamKey: 'must-not-leak' })
    });
    assert.equal(response.status, 200);
    const state = JSON.parse(response.body).state;
    assert.equal(state.scene, 'Main');
    assert.equal(state.viewerCount, 42);
    assert.equal(state.music.visible, false);
    assert.equal(JSON.stringify(state).includes('must-not-leak'), false);
    assert.equal(app.getPrivacyMode(), 'balanced');
  });
});

test('loopback-only bind is enforced at construction', () => {
  assert.throws(() => createStreamingServer({ host: '0.0.0.0' }), /must bind to loopback/);
  assert.throws(() => createStreamingServer({ token: 'short' }), /at least 32 bytes/);
});

test('health and state endpoints respond without exposing control token', async () => {
  await withServer(async base => {
    const health = await request(base + '/health');
    assert.equal(health.status, 200);
    assert.equal(JSON.parse(health.body).ok, true);
    const state = await request(base + '/v1/state');
    assert.equal(state.status, 200);
    assert.equal(state.headers['cache-control'], 'no-store');
    assert.equal(state.body.includes('test-control-token'), false);
  });
});

test('browser-source assets are served with restrictive security headers', async () => {
  await withServer(async base => {
    const page = await request(base + '/overlay.html');
    assert.equal(page.status, 200);
    assert.match(page.headers['content-security-policy'], /media-src 'none'/);
    assert.match(page.headers['referrer-policy'], /no-referrer/);
    assert.match(page.body, /src="overlay.js"/);
    const script = await request(base + '/overlay.js');
    assert.equal(script.status, 200);
    assert.match(script.body, /textContent/);
  });
});

test('control API rejects non-loopback browser origins', async () => {
  await withServer(async base => {
    const response = await request(base + '/v1/state', {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: 'Bearer test-control-token-0123456789abcdef', origin: 'https://attacker.example' },
      body: JSON.stringify({ privacyMode: 'full', roomTitle: 'Nope' })
    });
    assert.equal(response.status, 403);
  });
});

test('control API rejects non-JSON writes and oversized payloads', async () => {
  await withServer(async base => {
    const headers = { authorization: 'Bearer test-control-token-0123456789abcdef' };
    const wrongType = await request(base + '/v1/state', { method: 'POST', headers: { ...headers, 'content-type': 'text/plain' }, body: '{}' });
    assert.equal(wrongType.status, 415);
    const oversized = await request(base + '/v1/state', { method: 'POST', headers: { ...headers, 'content-type': 'application/json' }, body: JSON.stringify({ roomTitle: 'x'.repeat(17000) }) });
    assert.equal(oversized.status, 413);
  });
});

test('SSE subscriber receives subsequent state updates until its response closes', async () => {
  await withServer(async base => {
    const target = new URL(base + '/v1/events');
    let streamRequest;
    const result = await new Promise((resolve, reject) => {
      let data = '';
      let posted = false;
      const timeout = setTimeout(() => {
        if (streamRequest) streamRequest.destroy();
        reject(new Error('timed out waiting for SSE state update'));
      }, 1500);
      streamRequest = http.get(target, response => {
        response.on('data', chunk => {
          data += chunk.toString();
          if (!posted && data.includes('event: state')) {
            posted = true;
            request(base + '/v1/state', {
              method: 'POST',
              headers: { 'content-type': 'application/json', authorization: 'Bearer test-control-token-0123456789abcdef' },
              body: JSON.stringify({ privacyMode: 'balanced', roomTitle: 'SSE updated' })
            }).catch(error => { clearTimeout(timeout); reject(error); });
          }
          if (data.includes('SSE updated')) {
            clearTimeout(timeout);
            streamRequest.destroy();
            resolve(data);
          }
        });
      });
      streamRequest.on('error', error => {
        if (error.code !== 'ECONNRESET') { clearTimeout(timeout); reject(error); }
      });
    });
    assert.match(result, /SSE updated/);
  });
});

test('content-level redaction removes common PII, links, and credential patterns', () => {
  const state = normalizeState({
    roomTitle: 'Contact person@example.test or call +1 (555) 123-4567',
    status: 'token=supersecret https://private.example/path',
    scene: 'SSN 123-45-6789'
  }, 'balanced');
  const serialized = JSON.stringify(state);
  assert.equal(serialized.includes('person@example.test'), false);
  assert.equal(serialized.includes('555) 123-4567'), false);
  assert.equal(serialized.includes('supersecret'), false);
  assert.equal(serialized.includes('private.example'), false);
  assert.equal(serialized.includes('123-45-6789'), false);
});
