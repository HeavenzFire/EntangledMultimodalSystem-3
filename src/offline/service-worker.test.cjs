'use strict';
const fs = require('fs');
const vm = require('vm');
const { webcrypto } = require('crypto');

class TestCache {
  constructor() { this.items = new Map(); }
  key(request) { return typeof request === 'string' ? request : request.url; }
  async addAll(paths) { for (const path of paths) this.items.set(path, new Response(path)); }
  async put(request, response) { this.items.set(this.key(request), response.clone()); }
  async match(request) { const value = this.items.get(this.key(request)); return value && value.clone(); }
  async delete(request) { return this.items.delete(this.key(request)); }
  async keys() { return [...this.items.keys()].map(url => ({ url })); }
}
function workerHarness(fetchImpl = async () => new Response('network')) {
  const listeners = {}, stores = new Map(), deleted = [];
  const caches = {
    async open(name) { if (!stores.has(name)) stores.set(name, new TestCache()); return stores.get(name); },
    async keys() { return [...stores.keys()]; },
    async delete(name) { deleted.push(name); return stores.delete(name); }
  };
  const self = {
    location: { origin: 'https://app.test' }, clients: { claim: async () => {} },
    skipWaiting: async () => {}, addEventListener(name, fn) { listeners[name] = fn; }
  };
  const source = fs.readFileSync(require.resolve('./service-worker.js'), 'utf8');
  vm.runInNewContext(source, { self, caches, fetch: fetchImpl, URL, Response, crypto: webcrypto, Uint8Array, Promise });
  return { listeners, stores, deleted, caches };
}
async function dispatchFetch(h, request) {
  let responsePromise;
  h.listeners.fetch({ request, respondWith(promise) { responsePromise = promise; } });
  return responsePromise;
}
async function sha256(text) {
  const digest = await webcrypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
  return [...new Uint8Array(digest)].map(x => x.toString(16).padStart(2, '0')).join('');
}

describe('HeavenzFire service worker cache policy', () => {
  test('install precaches the shell before activation', async () => {
    const h = workerHarness();
    let wait;
    h.listeners.install({ waitUntil(p) { wait = p; } });
    await wait;
    expect(await h.caches.keys()).toContain('hf-offline-v1:shell');
    expect(await (await h.stores.get('hf-offline-v1:shell').match('/src/offline/offline.html')).text()).toContain("You're offline");
  });
  test('activation retires prior-version caches but keeps current caches', async () => {
    const h = workerHarness();
    await h.caches.open('hf-offline-v0:shell');
    await h.caches.open('hf-offline-v1:shell');
    let wait;
    h.listeners.activate({ waitUntil(p) { wait = p; } });
    await wait;
    expect(h.deleted).toContain('hf-offline-v0:shell');
    expect(await h.caches.keys()).toContain('hf-offline-v1:shell');
  });
  test('never intercepts mutation requests or cross-origin reads', async () => {
    const h = workerHarness();
    expect(await dispatchFetch(h, { method: 'POST', url: 'https://app.test/api', mode: 'cors', destination: '' })).toBeUndefined();
    expect(await dispatchFetch(h, { method: 'GET', url: 'https://other.test/app.js', mode: 'no-cors', destination: 'script' })).toBeUndefined();
  });
  test('serves a valid cached asset immediately while refreshing stale content', async () => {
    let calls = 0;
    const h = workerHarness(async () => { calls++; return new Response('fresh'); });
    const cache = await h.caches.open('hf-offline-v1:runtime');
    await cache.put('https://app.test/app.js', new Response('stale'));
    const response = await dispatchFetch(h, { method: 'GET', url: 'https://app.test/app.js', mode: 'no-cors', destination: 'script' });
    expect(await response.text()).toBe('stale');
    await new Promise(resolve => setImmediate(resolve));
    expect(calls).toBe(1);
    expect(await (await cache.match('https://app.test/app.js')).text()).toBe('fresh');
  });
  test('purges digest-mismatched cached assets and does not cache corrupt network bytes', async () => {
    const expected = await sha256('expected');
    const h = workerHarness(async () => new Response('tampered', { headers: { 'X-HF-SHA256': expected } }));
    const cache = await h.caches.open('hf-offline-v1:runtime');
    await cache.put('https://app.test/bundle.js', new Response('corrupt', { headers: { 'X-HF-SHA256': expected } }));
    const response = await dispatchFetch(h, { method: 'GET', url: 'https://app.test/bundle.js', mode: 'no-cors', destination: 'script' });
    expect(await response.text()).toBe('tampered');
    expect(await cache.match('https://app.test/bundle.js')).toBeUndefined();
  });
  test('falls back to offline shell when navigation network fails', async () => {
    const h = workerHarness(async () => { throw new Error('offline'); });
    const shell = await h.caches.open('hf-offline-v1:shell');
    await shell.put('/src/offline/offline.html', new Response('offline fallback'));
    const response = await dispatchFetch(h, { method: 'GET', url: 'https://app.test/dashboard', mode: 'navigate', destination: 'document' });
    expect(await response.text()).toBe('offline fallback');
  });
});
