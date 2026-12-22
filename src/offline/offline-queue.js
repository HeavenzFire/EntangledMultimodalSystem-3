'use strict';
const DEFAULTS = Object.freeze({ maxAttempts: 8, baseDelayMs: 1000, maxDelayMs: 300000, leaseMs: 30000 });
const TERMINAL = new Set(['conflict', 'dead']);
function stableId() {
  if (typeof crypto !== 'undefined' && crypto.randomUUID) return crypto.randomUUID();
  return `hf-${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
}
function clone(value) { return value == null ? value : JSON.parse(JSON.stringify(value)); }
function backoff(attempt, base, cap) {
  const exp = Math.min(cap, base * (2 ** Math.max(0, attempt - 1)));
  return Math.min(cap, Math.floor(exp * 0.8 + exp * 0.2 * ((attempt * 9301 + 49297) % 233280) / 233280));
}
class MemoryStore {
  constructor() { this.records = new Map(); }
  async put(record) { this.records.set(record.id, clone(record)); }
  async get(id) { return clone(this.records.get(id)); }
  async all() { return [...this.records.values()].map(clone); }
  async delete(id) { this.records.delete(id); }
  async clear() { this.records.clear(); }
}
class IndexedDBStore {
  constructor({ indexedDB = globalThis.indexedDB, name = 'heavenzfire-offline', version = 1 } = {}) {
    if (!indexedDB) throw new Error('IndexedDB is unavailable');
    this.indexedDB = indexedDB; this.name = name; this.version = version; this.dbPromise = null;
  }
  open() {
    if (this.dbPromise) return this.dbPromise;
    this.dbPromise = new Promise((resolve, reject) => {
      const request = this.indexedDB.open(this.name, this.version);
      request.onupgradeneeded = () => {
        const db = request.result;
        if (!db.objectStoreNames.contains('operations')) {
          const store = db.createObjectStore('operations', { keyPath: 'id' });
          store.createIndex('status_nextAttempt', ['status', 'nextAttemptAt']);
          store.createIndex('createdAt', 'createdAt');
        }
      };
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error || new Error('IndexedDB open failed'));
      request.onblocked = () => reject(new Error('IndexedDB upgrade blocked by another tab'));
    });
    return this.dbPromise;
  }
  async transaction(mode, action) {
    const db = await this.open();
    return new Promise((resolve, reject) => {
      const tx = db.transaction('operations', mode);
      let request;
      try { request = action(tx.objectStore('operations')); }
      catch (error) { reject(error); return; }
      tx.oncomplete = () => resolve(request && 'result' in request ? request.result : undefined);
      tx.onerror = () => reject(tx.error || new Error('IndexedDB transaction failed'));
      tx.onabort = () => reject(tx.error || new Error('IndexedDB transaction aborted'));
    });
  }
  put(record) { return this.transaction('readwrite', s => s.put(clone(record))); }
  get(id) { return this.transaction('readonly', s => s.get(id)); }
  all() { return this.transaction('readonly', s => s.getAll()); }
  delete(id) { return this.transaction('readwrite', s => s.delete(id)); }
  clear() { return this.transaction('readwrite', s => s.clear()); }
}
class OfflineQueue {
  constructor({ store = new IndexedDBStore(), fetcher = globalThis.fetch, now = () => Date.now(), options = {}, allowedOrigins = (typeof location !== 'undefined' ? [location.origin] : null) } = {}) {
    if (typeof fetcher !== 'function') throw new TypeError('A fetch implementation is required');
    this.store = store; this.fetcher = fetcher; this.now = now; this.options = { ...DEFAULTS, ...options }; this.allowedOrigins = allowedOrigins;
    this.running = false; this.runAgain = false;
  }
  async enqueue({ url, method = 'POST', headers = {}, body, idempotencyKey = stableId(), metadata = null }) {
    const parsed = new URL(url, typeof location !== 'undefined' ? location.href : 'http://localhost');
    if (!['http:', 'https:'].includes(parsed.protocol)) throw new TypeError('Only HTTP(S) operations can be queued');
    if (this.allowedOrigins && !this.allowedOrigins.includes(parsed.origin)) throw new TypeError('Cross-origin offline operations are disabled');
    const verb = String(method).toUpperCase();
    if (!['POST', 'PUT', 'PATCH', 'DELETE'].includes(verb)) throw new TypeError(`Unsafe queue method: ${verb}`);
    if (!idempotencyKey || typeof idempotencyKey !== 'string') throw new TypeError('idempotencyKey must be a non-empty string');
    for (const name of Object.keys(headers)) {
      if (['authorization', 'proxy-authorization', 'cookie', 'set-cookie'].includes(name.toLowerCase())) {
        throw new TypeError('Credential-bearing headers must not be persisted in the offline queue');
      }
    }
    const record = {
      id: stableId(), idempotencyKey, url: parsed.href, method: verb,
      headers: { ...headers, 'Idempotency-Key': idempotencyKey },
      body: body == null ? null : (typeof body === 'string' ? body : JSON.stringify(body)),
      metadata: clone(metadata), status: 'pending', attempts: 0, createdAt: this.now(),
      updatedAt: this.now(), nextAttemptAt: this.now(), leaseUntil: 0, lastError: null
    };
    await this.store.put(record);
    return clone(record);
  }
  async list() { return (await this.store.all()).sort((a, b) => a.createdAt - b.createdAt); }
  async counts() {
    return (await this.store.all()).reduce((acc, r) => { acc[r.status] = (acc[r.status] || 0) + 1; return acc; }, {});
  }
  async resolveConflict(id, { action, replacement } = {}) {
    const record = await this.store.get(id);
    if (!record || record.status !== 'conflict') throw new Error('Conflict record not found');
    if (action === 'discard') { await this.store.delete(id); return { discarded: true }; }
    if (action !== 'retry') throw new TypeError('Conflict action must be retry or discard');
    const next = { ...record, ...(replacement || {}), status: 'pending', attempts: 0, nextAttemptAt: this.now(), leaseUntil: 0, lastError: null, updatedAt: this.now() };
    next.id = record.id; next.headers = { ...next.headers, 'Idempotency-Key': next.idempotencyKey };
    await this.store.put(next);
    return clone(next);
  }
  async flush({ signal, limit = 100 } = {}) {
    if (this.running) { this.runAgain = true; return { skipped: true, reason: 'flush already active' }; }
    this.running = true;
    const report = { attempted: 0, delivered: 0, retried: 0, conflicts: 0, dead: 0, deferred: 0 };
    try {
      do {
        this.runAgain = false;
        const now = this.now();
        const pending = (await this.list()).filter(r => !TERMINAL.has(r.status) && r.nextAttemptAt <= now && (r.status !== 'inflight' || r.leaseUntil <= now)).slice(0, limit);
        for (const current of pending) {
          if (signal?.aborted) break;
          const record = { ...current, status: 'inflight', leaseUntil: this.now() + this.options.leaseMs, updatedAt: this.now() };
          await this.store.put(record); report.attempted++;
          try {
            const response = await this.fetcher(record.url, { method: record.method, headers: record.headers, body: record.body, signal });
            if (response.status === 409 || response.status === 412) {
              await this.store.put({ ...record, status: 'conflict', leaseUntil: 0, updatedAt: this.now(), lastError: `HTTP ${response.status}: reconciliation required` });
              report.conflicts++; continue;
            }
            if (response.ok || response.status === 204) { await this.store.delete(record.id); report.delivered++; continue; }
            if (response.status >= 400 && response.status < 500 && response.status !== 408 && response.status !== 429) {
              await this.store.put({ ...record, status: 'dead', leaseUntil: 0, updatedAt: this.now(), lastError: `Permanent HTTP ${response.status}` });
              report.dead++; continue;
            }
            throw new Error(`Retryable HTTP ${response.status}`);
          } catch (error) {
            if (signal?.aborted) {
              await this.store.put({ ...record, status: 'pending', leaseUntil: 0, nextAttemptAt: this.now(), updatedAt: this.now(), lastError: 'Flush aborted' });
              break;
            }
            const attempts = record.attempts + 1, exhausted = attempts >= this.options.maxAttempts;
            await this.store.put({ ...record, attempts, status: exhausted ? 'dead' : 'pending', leaseUntil: 0,
              nextAttemptAt: this.now() + backoff(attempts, this.options.baseDelayMs, this.options.maxDelayMs),
              updatedAt: this.now(), lastError: String(error?.message || error) });
            if (exhausted) report.dead++; else report.retried++;
          }
        }
      } while (this.runAgain && !signal?.aborted);
      return report;
    } finally { this.running = false; }
  }
}
if (typeof module !== 'undefined' && module.exports) module.exports = { OfflineQueue, IndexedDBStore, MemoryStore, backoff };
if (typeof self !== 'undefined') self.HeavenzFireOfflineQueue = { OfflineQueue, IndexedDBStore, MemoryStore, backoff };
