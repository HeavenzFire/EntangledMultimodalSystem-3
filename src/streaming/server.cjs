'use strict';

const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');

const MODES = new Set(['strict', 'balanced', 'full']);
const RIGHTS = new Set(['cleared', 'licensed', 'public-domain', 'user-owned', 'unknown', 'blocked']);
const APPROVED_RIGHTS = new Set(['cleared', 'licensed', 'public-domain', 'user-owned']);
const MAX_BODY = 16 * 1024;
const MAX_CLIENTS = 32;
const LOOPBACK = new Set(['127.0.0.1', '::1', '::ffff:127.0.0.1', 'localhost']);

function cleanText(value, max = 120) {
  if (typeof value !== 'string') return '';
  let text = value.replace(/[\u0000-\u001f\u007f]/g, ' ').replace(/\s+/g, ' ').trim();
  text = text
    .replace(/\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b/gi, '[redacted email]')
    .replace(/\b\d{3}-\d{2}-\d{4}\b/g, '[redacted number]')
    .replace(/\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{20,}|xox[baprs]-[A-Za-z0-9-]{10,})\b/g, '[redacted credential]')
    .replace(/\b(api[_-]?key|access[_-]?token|token|password|secret)\s*[:=]\s*[^\s,;]+/gi, '$1=[redacted]')
    .replace(/https?:\/\/[^\s]+/gi, '[link hidden]')
    .replace(/\+?\d[\d\s().-]{8,}\d/g, match => (match.match(/\d/g) || []).length >= 10 ? '[redacted phone]' : match);
  return text.slice(0, max);
}

function normalizeMusic(input) {
  if (!input || typeof input !== 'object' || Array.isArray(input)) return null;
  const rightsStatus = RIGHTS.has(input.rightsStatus) ? input.rightsStatus : 'unknown';
  if (!APPROVED_RIGHTS.has(rightsStatus)) {
    return { visible: false, rightsStatus, label: 'Music metadata hidden — rights not verified' };
  }
  const title = cleanText(input.title, 100);
  const artist = cleanText(input.artist, 80);
  if (!title && !artist) return null;
  return { visible: true, rightsStatus, title, artist };
}

function normalizeState(input, mode = 'strict') {
  if (!input || typeof input !== 'object' || Array.isArray(input)) throw new TypeError('state must be an object');
  if (!MODES.has(mode)) throw new TypeError('unsupported privacy mode');
  const state = {
    roomTitle: cleanText(input.roomTitle, 100),
    status: cleanText(input.status, 48) || 'OFFLINE',
    privacyMode: mode,
    updatedAt: new Date().toISOString()
  };
  if (mode !== 'strict') {
    state.scene = cleanText(input.scene, 64);
    const count = Number(input.viewerCount);
    state.viewerCount = Number.isSafeInteger(count) && count >= 0 && count <= 100000000 ? count : null;
    state.music = normalizeMusic(input.music);
  }
  if (mode === 'full') {
    state.category = cleanText(input.category, 48);
    state.startedAt = cleanText(input.startedAt, 40);
  }
  return state;
}

function isLoopbackRequest(req) {
  const remote = req.socket.remoteAddress || '';
  const host = (req.headers.host || '').split(':')[0].replace(/^\[|\]$/g, '').toLowerCase();
  return LOOPBACK.has(remote) && LOOPBACK.has(host);
}

function send(res, status, body, headers = {}) {
  res.writeHead(status, { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store', 'x-content-type-options': 'nosniff', ...headers });
  res.end(JSON.stringify(body));
}

function readJson(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    let oversized = false;
    req.on('data', chunk => {
      size += chunk.length;
      if (size > MAX_BODY) { oversized = true; return; }
      if (!oversized) chunks.push(chunk);
    });
    req.on('end', () => {
      if (oversized) return reject(Object.assign(new Error('request body too large'), { statusCode: 413 }));
      try { resolve(JSON.parse(Buffer.concat(chunks).toString('utf8'))); }
      catch { reject(Object.assign(new Error('invalid JSON body'), { statusCode: 400 })); }
    });
    req.on('error', reject);
  });
}

function createStreamingServer(options = {}) {
  const host = options.host || '127.0.0.1';
  if (!['127.0.0.1', '::1', 'localhost'].includes(host)) throw new Error('streaming control server must bind to loopback');
  const token = options.token || process.env.HF_STREAMING_TOKEN || '';
  if (token && Buffer.byteLength(token) < 32) throw new Error('HF_STREAMING_TOKEN must be at least 32 bytes');
  const initialMode = options.privacyMode || 'strict';
  if (!MODES.has(initialMode)) throw new Error('invalid initial privacy mode');
  let mode = initialMode;
  let state = normalizeState(options.initialState || {}, mode);
  const clients = new Set();

  function publish() {
    const payload = 'event: state\ndata: ' + JSON.stringify(state) + '\n\n';
    for (const client of clients) {
      if (client.writableLength > 64 * 1024) { client.destroy(); clients.delete(client); continue; }
      client.write(payload);
    }
  }

  const server = http.createServer(async (req, res) => {
    if (!isLoopbackRequest(req)) return send(res, 403, { error: 'loopback access only' });
    const url = new URL(req.url, 'http://' + (req.headers.host || '127.0.0.1'));
    const staticFiles = {
      '/overlay.html': ['overlay.html', 'text/html; charset=utf-8'],
      '/overlay.css': ['overlay.css', 'text/css; charset=utf-8'],
      '/overlay.js': ['overlay.js', 'text/javascript; charset=utf-8']
    };
    if (req.method === 'GET' && staticFiles[url.pathname]) {
      const [file, contentType] = staticFiles[url.pathname];
      const body = fs.readFileSync(path.join(__dirname, file));
      res.writeHead(200, { 'content-type': contentType, 'cache-control': 'no-store', 'x-content-type-options': 'nosniff', 'content-security-policy': "default-src 'self'; connect-src 'self'; img-src 'none'; media-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'self'", 'referrer-policy': 'no-referrer' });
      return res.end(body);
    }
    if (req.method === 'GET' && url.pathname === '/health') return send(res, 200, { ok: true, privacyMode: mode, clients: clients.size });
    if (req.method === 'GET' && url.pathname === '/v1/state') return send(res, 200, state);
    if (req.method === 'GET' && url.pathname === '/v1/events') {
      if (clients.size >= MAX_CLIENTS) return send(res, 503, { error: 'subscriber limit reached' });
      res.writeHead(200, { 'content-type': 'text/event-stream; charset=utf-8', 'cache-control': 'no-store', connection: 'keep-alive', 'x-content-type-options': 'nosniff' });
      res.write('event: state\ndata: ' + JSON.stringify(state) + '\n\n');
      clients.add(res);
      res.on('close', () => clients.delete(res));
      return;
    }
    if (req.method === 'POST' && url.pathname === '/v1/state') {
      if (!token) return send(res, 503, { error: 'control API disabled: set HF_STREAMING_TOKEN' });
      if (!/^application\/json(?:;|$)/i.test(req.headers['content-type'] || '')) return send(res, 415, { error: 'content-type must be application/json' });
      const supplied = (req.headers.authorization || '').replace(/^Bearer\s+/i, '');
      const a = Buffer.from(supplied);
      const b = Buffer.from(token);
      if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) return send(res, 401, { error: 'unauthorized' });
      if (req.headers.origin) {
        let origin;
        try { origin = new URL(req.headers.origin); } catch { return send(res, 403, { error: 'invalid origin' }); }
        if (!['http:', 'https:'].includes(origin.protocol) || !LOOPBACK.has(origin.hostname.toLowerCase())) return send(res, 403, { error: 'origin not allowed' });
      }
      try {
        const body = await readJson(req);
        const nextMode = body.privacyMode === undefined ? mode : body.privacyMode;
        if (!MODES.has(nextMode)) return send(res, 400, { error: 'privacyMode must be strict, balanced, or full' });
        mode = nextMode;
        state = normalizeState(body, mode);
        publish();
        return send(res, 200, { ok: true, state });
      } catch (error) {
        return send(res, error.statusCode || 400, { error: error.message || 'invalid request' });
      }
    }
    return send(res, 404, { error: 'not found' });
  });

  server.on('close', () => { for (const client of clients) client.destroy(); clients.clear(); });
  return { server, getState: () => ({ ...state }), getPrivacyMode: () => mode, publish };
}

if (require.main === module) {
  const port = Number(process.env.HF_STREAMING_PORT || 8787);
  const app = createStreamingServer();
  app.server.listen(port, '127.0.0.1', () => process.stdout.write('HeavenzFire streaming overlay API listening on http://127.0.0.1:' + port + '\n'));
}

module.exports = { createStreamingServer, normalizeState, normalizeMusic, cleanText, MODES, RIGHTS };
