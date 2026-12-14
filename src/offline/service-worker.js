'use strict';
/* Bump BUILD_ID whenever the precache shell or cache contract changes. */
const BUILD_ID = 'hf-offline-v1';
const SHELL_CACHE = `${BUILD_ID}:shell`;
const RUNTIME_CACHE = `${BUILD_ID}:runtime`;
const PRECACHE = ['/', '/src/offline/offline.html'];
const MAX_RUNTIME_ENTRIES = 80;
self.addEventListener('install', event => event.waitUntil((async () => {
  const cache = await caches.open(SHELL_CACHE);
  await cache.addAll(PRECACHE);
  // Deliberately do not skipWaiting: open tabs may still depend on the old worker.
})()));
self.addEventListener('activate', event => event.waitUntil((async () => {
  const keys = await caches.keys();
  await Promise.all(keys.filter(k => k.startsWith('hf-offline-') && ![SHELL_CACHE, RUNTIME_CACHE].includes(k)).map(k => caches.delete(k)));
  await self.clients.claim();
})()));
async function digestHex(buffer) {
  const digest = await crypto.subtle.digest('SHA-256', buffer);
  return [...new Uint8Array(digest)].map(b => b.toString(16).padStart(2, '0')).join('');
}
async function integrityValid(response) {
  const expected = response.headers.get('X-HF-SHA256');
  if (!expected) return true;
  return (await digestHex(await response.clone().arrayBuffer())) === expected.trim().toLowerCase();
}
async function verifiedCachePut(cache, request, response) {
  if (!response || !response.ok || response.type === 'opaque') return false;
  if (!(await integrityValid(response))) { await cache.delete(request); return false; }
  await cache.put(request, response.clone()); return true;
}
async function trimRuntimeCache() {
  const cache = await caches.open(RUNTIME_CACHE), keys = await cache.keys();
  if (keys.length > MAX_RUNTIME_ENTRIES) await Promise.all(keys.slice(0, keys.length - MAX_RUNTIME_ENTRIES).map(key => cache.delete(key)));
}
async function navigation(request) {
  const cache = await caches.open(SHELL_CACHE);
  try {
    const response = await fetch(request);
    if (response.ok) {
      if (!(await integrityValid(response))) return Response.error();
      await verifiedCachePut(cache, request, response);
    }
    return response;
  } catch (_) { return (await cache.match(request)) || (await cache.match('/src/offline/offline.html')) || Response.error(); }
}
async function asset(request) {
  const cache = await caches.open(RUNTIME_CACHE), cached = await cache.match(request);
  if (cached && await integrityValid(cached)) {
    fetch(request).then(response => verifiedCachePut(cache, request, response)).then(trimRuntimeCache).catch(() => {});
    return cached;
  }
  if (cached) await cache.delete(request);
  try {
    const response = await fetch(request);
    if (response.ok && !(await integrityValid(response))) return Response.error();
    await verifiedCachePut(cache, request, response); await trimRuntimeCache(); return response;
  } catch (_) { return cached || Response.error(); }
}
self.addEventListener('fetch', event => {
  const request = event.request;
  if (request.method !== 'GET') return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;
  if (request.mode === 'navigate') { event.respondWith(navigation(request)); return; }
  if (['script', 'style', 'image', 'font', 'worker'].includes(request.destination)) event.respondWith(asset(request));
});
self.addEventListener('message', event => {
  const data = event.data || {};
  if (data.type === 'HF_CACHE_STATUS') event.waitUntil((async () => {
    const names = await caches.keys();
    event.source?.postMessage({ type: 'HF_CACHE_STATUS_RESULT', build: BUILD_ID, caches: names.filter(n => n.startsWith('hf-offline-')) });
  })());
  if (data.type === 'HF_ACTIVATE_UPDATE') self.skipWaiting();
});
