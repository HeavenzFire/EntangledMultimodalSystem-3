'use strict';

const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');
const assert = require('node:assert/strict');

function mockFn(implementation = () => undefined) {
  function mock(...args) {
    mock.mock.calls.push(args);
    return implementation.apply(this, args);
  }
  mock.mock = { calls: [] };
  return mock;
}

function loadWorker(fetchImpl = global.fetch) {
  const handlers = {};
  const cacheStore = new Map();
  const cache = {
    addAll: mockFn(async urls => urls.forEach(url => cacheStore.set(url, { cached: url }))),
    put: mockFn(async (request, response) => cacheStore.set(request.url || request, response)),
    match: mockFn(async request => cacheStore.get(request.url || request) || null)
  };
  const caches = {
    open: mockFn(async () => cache),
    keys: mockFn(async () => [...cacheStore.keys(), 'entangled-shell-old']),
    delete: mockFn(async key => key === 'entangled-shell-old'),
    match: mockFn(async request => cacheStore.get(request.url || request) || null)
  };
  const self = {
    location: { href: 'https://example.test/ide/sw.js', origin: 'https://example.test' },
    origin: 'https://example.test',
    addEventListener: (name, fn) => { handlers[name] = fn; },
    skipWaiting: mockFn(async () => {}),
    clients: { claim: mockFn(async () => {}) }
  };
  const source = fs.readFileSync(path.join(__dirname, '..', 'src', 'ide_system', 'frontend', 'sw.js'), 'utf8');
  vm.runInNewContext(source, { self, caches, fetch: fetchImpl, URL, Promise, Error });
  return { handlers, caches, cache, self, cacheStore };
}

test('service worker installs and precaches the application shell before skipWaiting', async () => {
  const worker = loadWorker();
  let pending;
  worker.handlers.install({ waitUntil: promise => { pending = promise; } });
  await pending;
  assert.equal(JSON.stringify(worker.cache.addAll.mock.calls[0]), JSON.stringify([['https://example.test/ide/ide_interface.html']]));
  assert.equal(worker.self.skipWaiting.mock.calls.length, 1);
});

test('activation removes only stale app caches and claims clients', async () => {
  const worker = loadWorker();
  let pending;
  worker.handlers.activate({ waitUntil: promise => { pending = promise; } });
  await pending;
  assert.ok(worker.caches.delete.mock.calls.some(args => args[0] === 'entangled-shell-old'));
  assert.equal(worker.self.clients.claim.mock.calls.length, 1);
});

test('fetch handler bypasses non-GET, cross-origin, and API requests', () => {
  const worker = loadWorker();
  const respondWith = mockFn();
  worker.handlers.fetch({ request: { method: 'POST', url: 'https://example.test/api/run', mode: 'cors' }, respondWith });
  worker.handlers.fetch({ request: { method: 'GET', url: 'https://other.test/app.js', mode: 'cors' }, respondWith });
  assert.equal(respondWith.mock.calls.length, 0);
});

test('same-origin static GET requests use cache-first and populate cache', async () => {
  const response = { ok: true, clone: () => ({ copied: true }) };
  const mockFetch = mockFn(async () => response);
  const worker = loadWorker(mockFetch);
  let pending;
  worker.handlers.fetch({
    request: { method: 'GET', url: 'https://example.test/app.js', mode: 'cors' },
    respondWith: promise => { pending = promise; }
  });
  assert.strictEqual(await pending, response);
  assert.equal(mockFetch.mock.calls.length, 1);
  assert.ok(worker.cache.put.mock.calls.length > 0);
});

test('navigation falls back to the cached application shell when offline', async () => {
  const worker = loadWorker(mockFn(async () => { throw new Error('offline'); }));
  const shell = { cached: 'application-shell' };
  worker.cacheStore.set('https://example.test/ide/ide_interface.html', shell);
  let pending;
  worker.handlers.fetch({
    request: { method: 'GET', url: 'https://example.test/ide/home', mode: 'navigate' },
    respondWith: promise => { pending = promise; }
  });
  assert.strictEqual(await pending, shell);
});

test('same-origin API GET requests bypass the cache', () => {
  const worker = loadWorker();
  const respondWith = mockFn();
  worker.handlers.fetch({
    request: { method: 'GET', url: 'https://example.test/api/status', mode: 'cors' },
    respondWith
  });
  assert.equal(respondWith.mock.calls.length, 0);
});

test('SKIP_WAITING update message activates the waiting worker', () => {
  const worker = loadWorker();
  worker.handlers.message({ data: { type: 'SKIP_WAITING' } });
  assert.equal(worker.self.skipWaiting.mock.calls.length, 1);
});
