'use strict';

const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function loadWorker() {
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
  vm.runInNewContext(source, { self, caches, fetch: global.fetch, URL, Promise, Error });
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
  const worker = loadWorker();
  const response = { ok: true, clone: () => ({ copied: true }) };
  const previousFetch = global.fetch;
  global.fetch = jest.fn(async () => response);
  try {
    let pending;
    worker.handlers.fetch({
      request: { method: 'GET', url: 'https://example.test/app.js', mode: 'cors' },
      respondWith: promise => { pending = promise; }
    });
    await expect(pending).resolves.toBe(response);
    expect(global.fetch).toHaveBeenCalledTimes(1);
    expect(worker.cache.put).toHaveBeenCalled();
  } finally {
    global.fetch = previousFetch;
  }
});
