# Agent 52 — Offline Mode

Browser-first offline foundation: versioned PWA shell caching, optional SHA-256 cache verification, durable IndexedDB mutation queueing, and explicit reconnect reconciliation.

## Components
- `service-worker.js`: same-origin GET caching only; network-first navigation; stale-while-revalidate assets; old-cache retirement; bounded runtime cache; optional `X-HF-SHA256` integrity enforcement. Mutations are never intercepted.
- `offline-queue.js`: IndexedDB store with injectable adapter; request validation; idempotency keys; FIFO replay; bounded exponential retry; dead-letter retention; HTTP 409/412 conflict quarantine and explicit resolution.
- `offline.html`: offline fallback.

## Integration
Serve the worker and fallback over HTTPS (localhost is accepted). Register it from the app entrypoint:
```js
await navigator.serviceWorker.register('/src/offline/service-worker.js', { scope: '/' });
```
Because the worker is nested below the root, the server must send `Service-Worker-Allowed: /`; alternatively deploy it at `/service-worker.js` and adjust the path. Instantiate the queue:
```js
const queue = new HeavenzFireOfflineQueue.OfflineQueue();
await queue.enqueue({ url: '/api/operations', method: 'POST', body: { action: 'save' } });
addEventListener('online', () => queue.flush());
if (navigator.onLine) queue.flush();
```

By default, the queue accepts only same-origin URLs in browsers and rejects credential-bearing headers (`Authorization`, `Cookie`, etc.) so credentials are not persisted in IndexedDB. Authentication should use the app's same-origin session; do not place bearer tokens in queued headers. IndexedDB is not encrypted by this module: do not enqueue passwords, private keys, bearer tokens, or other secrets, and rely on the device's OS account/storage protection. The API must honor `Idempotency-Key` server-side. A client cannot guarantee exactly-once effects after a crash between server commit and local acknowledgement. Use conditional writes/version fields; 409/412 responses are quarantined for explicit reconciliation, never blindly overwritten.

## Cache integrity
A cached response carrying `X-HF-SHA256` is verified against SHA-256 of its body before storage and before serving. Assets without the header remain cacheable for compatibility but are not cryptographically authenticated. Strict deployments must publish the digest header for every asset and serve the worker over HTTPS. Bump `BUILD_ID` whenever shell assets or cache semantics change.

## Tests
`offline-queue.test.cjs` covers unsafe methods, persistence-before-send, FIFO replay, idempotency, transient retry, 409 conflict quarantine, permanent 4xx dead letters, retry exhaustion, concurrent flush exclusion, and capped backoff. `service-worker.test.cjs` covers install precache, old-cache retirement, mutation/cross-origin bypass, stale-while-revalidate, digest mismatch rejection, and offline navigation fallback. Run both with `npx jest src/offline --runInBand`.

## Explicit limits
- Foreground startup/online flushing is the portable baseline; Background Sync can be added where supported.
- Exactly-once delivery requires server-side idempotency support.
- Conflict resolution is explicit; no last-write-wins assumption is made.
