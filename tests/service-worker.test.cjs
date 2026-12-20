'use strict';

const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function loadWorker(fetchImpl = global.fetch) {
  const handlers = {};
  const cacheStore = new Map();
  const cache = {
    addAll: jest.fn(async urls => urls.forEach(url => cacheStore.set(url, { cached: url }))),
    put: jest.fn(async (request, response) => cacheStore.set(request.url || request, response)),
    match: jest.fn(async request => cacheStore.get(request.url || request) || null)
  };
  const caches = {
    open: jest.fn(async () => cache),
    keys: jest.fn(async () => [...cacheStore.keys(), 'entangled-shell-old']),
    delete: jest.fn(async key => key === 'entangled-shell-old'),
    match: jest.fn(async request => cacheStore.get(request.url || request) || null)
  };
  const self = {
    location: { href: 'https://example.test/ide/sw.js', origin: 'https://example.test' },
    origin: 'https://example.test',
    addEventListener: (name, fn) => { handlers[name] = fn; },
    skipWaiting: jest.fn(async () => {}),
    clients: { claim: jest.fn(async () => {}) }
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
  expect(worker.cache.addAll).toHaveBeenCalledWith(['https://example.test/ide/ide_interface.html']);
  expect(worker.self.skipWaiting).toHaveBeenCalledTimes(1);
});

test('activation removes only stale app caches and claims clients', async () => {
  const worker = loadWorker();
  let pending;
  worker.handlers.activate({ waitUntil: promise => { pending = promise; } });
  await pending;
  expect(worker.caches.delete).toHaveBeenCalledWith('entangled-shell-old');
  expect(worker.self.clients.claim).toHaveBeenCalledTimes(1);
});

test('fetch handler bypasses non-GET, cross-origin, and API requests', () => {
  const worker = loadWorker();
  const respondWith = jest.fn();
  worker.handlers.fetch({ request: { method: 'POST', url: 'https://example.test/api/run', mode: 'cors' }, respondWith });
  worker.handlers.fetch({ request: { method: 'GET', url: 'https://other.test/app.js', mode: 'cors' }, respondWith });
  expect(respondWith).not.toHaveBeenCalled();
});

test('same-origin static GET requests use cache-first and populate cache', async () => {
  const response = { ok: true, clone: () => ({ copied: true }) };
  const mockFetch = jest.fn(async () => response);
  const worker = loadWorker(mockFetch);
  let pending;
  worker.handlers.fetch({
    request: { method: 'GET', url: 'https://example.test/app.js', mode: 'cors' },
    respondWith: promise => { pending = promise; }
  });
  await expect(pending).resolves.toBe(response);
  expect(mockFetch).toHaveBeenCalledTimes(1);
  expect(worker.cache.put).toHaveBeenCalled();
});

test('navigation falls back to the cached application shell when offline', async () => {
  const worker = loadWorker(jest.fn(async () => { throw new Error('offline'); }));
  const shell = { cached: 'application-shell' };
  worker.cacheStore.set('https://example.test/ide/ide_interface.html', shell);
  let pending;
  worker.handlers.fetch({
    request: { method: 'GET', url: 'https://example.test/ide/home', mode: 'navigate' },
    respondWith: promise => { pending = promise; }
  });
  await expect(pending).resolves.toBe(shell);
});

test('same-origin API GET requests bypass the cache', () => {
  const worker = loadWorker();
  const respondWith = jest.fn();
  worker.handlers.fetch({
    request: { method: 'GET', url: 'https://example.test/api/status', mode: 'cors' },
    respondWith
  });
  expect(respondWith).not.toHaveBeenCalled();
});

test('SKIP_WAITING update message activates the waiting worker', () => {
  const worker = loadWorker();
  worker.handlers.message({ data: { type: 'SKIP_WAITING' } });
  expect(worker.self.skipWaiting).toHaveBeenCalledTimes(1);
});
