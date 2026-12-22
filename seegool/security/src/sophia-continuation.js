'use strict';
/* Console Sophia continuation designs, branch-only.
   Ternary standard, living dispatcher, HMAC evidence (W03), ReDoS safeFilter,
   IndexedDB 28.8MB budget, CLS contain-layout fix, storage migration.
   No worker authorizes itself; +1 AFFIRM protocol unchanged; no main merge here. */
const crypto = require('node:crypto');
const core = require('./security-core');
const { authorizeWorkerAction } = require('./workers');

/* ---------- Ternary standard: AFFIRM=+1, UNKNOWN=0, REJECT=-1 ---------- */
const Ternary = Object.freeze({ REJECT: -1, UNKNOWN: 0, AFFIRM: 1 });
function ternaryFromVote(vote) {
  if (vote === '+1 AFFIRM' || vote === 1) return Ternary.AFFIRM;
  if (vote === 'REJECT' || vote === -1) return Ternary.REJECT;
  return Ternary.UNKNOWN; // NEEDS-EVIDENCE and anything unrecognized stay 0, never +1
}
function ternaryToVote(t) {
  return t === 1 ? '+1 AFFIRM' : t === -1 ? 'REJECT' : 'NEEDS-EVIDENCE';
}
const tNot = (a) => (a === 0 ? 0 : -a);
const tAnd = (a, b) => Math.min(a, b); // Kleene logic: -1 dominates, then 0
const tOr = (a, b) => Math.max(a, b);
function ternaryConsensus(votes, requiredAffirms) {
  const required = requiredAffirms == null ? 2 : requiredAffirms;
  const values = (votes || []).map(ternaryFromVote);
  const affirm = values.filter((v) => v === 1).length;
  const reject = values.filter((v) => v === -1).length;
  const unknown = values.filter((v) => v === 0).length;
  const value = reject > 0 ? -1 : (affirm >= required && unknown === 0 ? 1 : 0);
  return { value, vote: ternaryToVote(value), affirm, reject, unknown, required };
}

/* ---------- Living dispatcher: bounded queue, heartbeat, dead letters ---------- */
class LivingDispatcher {
  constructor(opts) {
    const o = opts || {};
    this.maxQueue = o.maxQueue || 100;
    this.maxRetries = o.maxRetries == null ? 2 : o.maxRetries;
    this.handlers = new Map(); this.queue = []; this.deadLetters = [];
    this.stats = { dispatched: 0, completed: 0, denied: 0, failed: 0, retried: 0 };
    this.lastHeartbeatAt = null;
  }
  register(worker, handler) {
    if (typeof handler !== 'function') throw new Error('handler must be a function');
    this.handlers.set(worker, { handler, lastSeenAt: Date.now(), alive: true });
    return this;
  }
  heartbeat(worker, now) {
    const entry = this.handlers.get(worker);
    if (!entry) return { ok: false, reason: 'unknown-worker' };
    entry.lastSeenAt = now || Date.now(); entry.alive = true;
    this.lastHeartbeatAt = entry.lastSeenAt;
    return { ok: true, worker, at: entry.lastSeenAt };
  }
  health(now, staleMs) {
    const t = now || Date.now(); const stale = staleMs || 60000;
    const workers = {};
    for (const [id, e] of this.handlers) workers[id] = { alive: t - e.lastSeenAt <= stale, lastSeenAt: e.lastSeenAt };
    return { workers, queueDepth: this.queue.length, deadLetters: this.deadLetters.length, stats: { ...this.stats } };
  }
  async dispatch(job) {
    const j = job || {};
    if (this.queue.length >= this.maxQueue) { this.stats.denied += 1; return { ok: false, reason: 'queue-full' }; }
    const verdict = authorizeWorkerAction(j); // capability + worker contract; no self-authorization
    if (!verdict.ok) { this.stats.denied += 1; return verdict; }
    const entry = this.handlers.get(j.worker);
    if (!entry) { this.stats.denied += 1; return { ok: false, reason: 'no-handler-registered' }; }
    this.queue.push(j); this.stats.dispatched += 1;
    try {
      let attempt = 0;
      for (;;) {
        try {
          const result = await entry.handler(j.payload, { worker: j.worker, action: j.action, attempt });
          this.stats.completed += 1; entry.lastSeenAt = Date.now();
          return { ok: true, reason: 'completed', result, attempts: attempt + 1 };
        } catch (err) {
          if (attempt >= this.maxRetries) {
            this.stats.failed += 1;
            this.deadLetters.push({ worker: j.worker, action: j.action, error: String(err && err.message || err), attempts: attempt + 1 });
            return { ok: false, reason: 'handler-failed', attempts: attempt + 1 };
          }
          attempt += 1; this.stats.retried += 1;
        }
      }
    } finally { this.queue = this.queue.filter((q) => q !== j); }
  }
}

/* ---------- HMAC evidence for W03 Drive/Files ---------- */
function signEvidence(record, secret) {
  if (!secret || String(secret).length < 16) throw new Error('secret must be at least 16 characters');
  const body = { ...record }; delete body.evidenceHmac;
  const mac = crypto.createHmac('sha256', secret).update(core.stable(body)).digest('hex');
  return { ...body, evidenceHmac: mac };
}
function verifyEvidence(record, secret) {
  if (!record || !record.evidenceHmac || !secret) return { ok: false, reason: 'missing-hmac-or-secret' };
  const expected = signEvidence(record, secret).evidenceHmac;
  return core.safeEqual(expected, record.evidenceHmac)
    ? { ok: true, reason: 'hmac-verified' } : { ok: false, reason: 'hmac-mismatch' };
}
function chainEvidence(records, secret) {
  let prev = 'GENESIS'; const out = [];
  for (const record of records || []) {
    const signed = signEvidence({ ...record, prevEvidenceHash: prev }, secret);
    prev = core.sha256(core.stable(signed)); out.push(signed);
  }
  return { records: out, head: prev, count: out.length };
}
function verifyEvidenceChain(records, secret) {
  let prev = 'GENESIS';
  for (const record of records || []) {
    if (record.prevEvidenceHash !== prev) return { ok: false, reason: 'chain-break' };
    const v = verifyEvidence(record, secret); if (!v.ok) return v;
    prev = core.sha256(core.stable(record));
  }
  return { ok: true, count: (records || []).length, head: prev };
}

/* ---------- ReDoS-resistant safeFilter ---------- */
function safeFilter(items, opts) {
  const o = opts || {};
  const maxItems = o.maxItems || 10000;
  const maxValueLength = o.maxValueLength || 10000;
  const compiled = core.compileSafeRegex(o.pattern, o);
  if (!compiled.ok) return { ok: false, reason: compiled.reason, items: [], scanned: 0 };
  const list = Array.isArray(items) ? items : [];
  const scanned = Math.min(list.length, maxItems);
  const matched = [];
  for (let i = 0; i < scanned; i++) {
    const raw = o.field ? (list[i] && list[i][o.field]) : list[i];
    const value = String(raw == null ? '' : raw);
    if (value.length > maxValueLength) continue; // oversized values never reach the regex
    if (compiled.regex.test(value)) matched.push(list[i]);
  }
  return { ok: true, items: matched, scanned, truncated: list.length > scanned };
}

/* ---------- IndexedDB 28.8MB budget ---------- */
const IDB_BUDGET_BYTES = Math.floor(28.8 * 1024 * 1024); // 30,198,988 bytes
const estimateBytes = (value) => Buffer.byteLength(JSON.stringify(value == null ? null : value), 'utf8');
function planEviction(entries, incomingBytes, budgetBytes) {
  const budget = budgetBytes || IDB_BUDGET_BYTES;
  const list = (entries || []).slice();
  let total = list.reduce((sum, e) => sum + (e.bytes || 0), 0);
  const evict = [];
  const candidates = list.filter((e) => !e.protected)
    .sort((a, b) => (a.lastAccessAt || 0) - (b.lastAccessAt || 0)); // LRU first
  for (const candidate of candidates) {
    if (total + incomingBytes <= budget) break;
    evict.push(candidate.key); total -= candidate.bytes || 0;
  }
  return { evict, fits: total + incomingBytes <= budget, projectedBytes: total + incomingBytes, budgetBytes: budget };
}
class BudgetedStore {
  constructor(opts) { this.budgetBytes = (opts && opts.budgetBytes) || IDB_BUDGET_BYTES; this.map = new Map(); }
  totalBytes() { let n = 0; for (const e of this.map.values()) n += e.bytes; return n; }
  put(key, value, opts) {
    const o = opts || {}; const bytes = estimateBytes(value);
    if (bytes > this.budgetBytes) return { ok: false, reason: 'entry-exceeds-budget', bytes, budgetBytes: this.budgetBytes };
    const others = [...this.map.entries()].filter(([k]) => k !== key)
      .map(([k, e]) => ({ key: k, bytes: e.bytes, lastAccessAt: e.lastAccessAt, protected: e.protected }));
    const plan = planEviction(others, bytes, this.budgetBytes);
    if (!plan.fits) return { ok: false, reason: 'budget-exceeded', ...plan };
    for (const evicted of plan.evict) this.map.delete(evicted);
    this.map.set(key, { value, bytes, lastAccessAt: o.now || Date.now(), protected: !!o.protected });
    return { ok: true, bytes, evicted: plan.evict, totalBytes: this.totalBytes(), budgetBytes: this.budgetBytes };
  }
  get(key, now) {
    const entry = this.map.get(key); if (!entry) return undefined;
    entry.lastAccessAt = now || Date.now(); return entry.value;
  }
  delete(key) { return this.map.delete(key); }
}
function createIndexedDbStore(opts) {
  const o = opts || {};
  if (!o.indexedDB || typeof o.indexedDB.open !== 'function')
    return { ok: false, status: 'NEEDS-EVIDENCE', reason: 'indexeddb-unavailable-in-this-runtime' };
  return { ok: true, budgetBytes: o.budgetBytes || IDB_BUDGET_BYTES,
    dbName: o.dbName || 'seegool', storeName: o.storeName || 'entries',
    note: 'Budget enforcement via BudgetedStore/planEviction before every IndexedDB write.' };
}

/* ---------- CLS fix: contain layout + reserved space ---------- */
function clsSafeBox(opts) {
  const o = opts || {}; const width = o.width || 16; const height = o.height || 9;
  return { contain: 'layout paint', aspectRatio: width + ' / ' + height,
    minHeight: (o.minHeightPx || 0) + 'px', overflow: 'hidden' };
}
function clsSafeCss(selector, opts) {
  const o = opts || {};
  return String(selector || '.seegool-embed') + ' { contain: layout paint; ' +
    'content-visibility: auto; contain-intrinsic-size: auto ' + (o.intrinsicHeightPx || 320) + 'px; ' +
    'aspect-ratio: ' + (o.width || 16) + ' / ' + (o.height || 9) + '; overflow: hidden; }';
}

/* ---------- Storage migration: versioned, idempotent, rollback-safe ---------- */
const MIGRATIONS = {
  1: (snapshot) => { // v1 -> v2: default visibility, never widen sharing
    for (const entry of Object.values(snapshot.entries || {}))
      if (entry && entry.visibility == null) entry.visibility = 'private';
    snapshot.schemaVersion = 2; return snapshot;
  },
  2: (snapshot) => { // v2 -> v3: ternary vote field defaults to UNKNOWN (0)
    for (const entry of Object.values(snapshot.entries || {}))
      if (entry && entry.ternaryVote == null) entry.ternaryVote = Ternary.UNKNOWN;
    snapshot.schemaVersion = 3; return snapshot;
  },
};
const LATEST_SCHEMA_VERSION = 3;
function migrateStorage(snapshot, targetVersion) {
  const target = targetVersion == null ? LATEST_SCHEMA_VERSION : targetVersion;
  if (!snapshot || typeof snapshot !== 'object') return { ok: false, reason: 'invalid-snapshot' };
  const from = snapshot.schemaVersion || 1;
  if (!(from >= 1 && from <= LATEST_SCHEMA_VERSION)) return { ok: false, reason: 'unknown-schema-version' };
  if (!(target >= from && target <= LATEST_SCHEMA_VERSION)) return { ok: false, reason: 'unsupported-target-version' };
  const original = JSON.parse(JSON.stringify(snapshot));
  const beforeChecksum = core.sha256(core.stable(original));
  try {
    let working = JSON.parse(JSON.stringify(snapshot));
    if (!working.entries) working.entries = {};
    for (let v = from; v < target; v++) working = MIGRATIONS[v](working);
    working.schemaVersion = target;
    return { ok: true, snapshot: working, from, to: target,
      beforeChecksum, afterChecksum: core.sha256(core.stable(working)),
      idempotent: from === target };
  } catch (err) {
    return { ok: false, reason: 'migration-failed-rolled-back', snapshot: original,
      error: String(err && err.message || err) };
  }
}

module.exports = { Ternary, ternaryFromVote, ternaryToVote, tNot, tAnd, tOr, ternaryConsensus,
  LivingDispatcher, signEvidence, verifyEvidence, chainEvidence, verifyEvidenceChain,
  safeFilter, IDB_BUDGET_BYTES, estimateBytes, planEviction, BudgetedStore,
  createIndexedDbStore, clsSafeBox, clsSafeCss, MIGRATIONS, LATEST_SCHEMA_VERSION, migrateStorage };
