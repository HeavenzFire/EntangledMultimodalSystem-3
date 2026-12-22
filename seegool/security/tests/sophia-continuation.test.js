'use strict';
const core = require('../src/security-core');
const s = require('../src/sophia-continuation');
const SECRET = 'test-secret-at-least-16-chars';
const NOW = Date.parse('2026-12-19T20:39:00Z');
const tokenFor = (worker, action) => core.issueCapability({ secret: SECRET,
  issuer: 'seegool-authority', subject: 'zachary', worker, actions: [action], now: NOW });

describe('ternary standard', () => {
  test('votes map to +1/0/-1 and unknown never becomes affirm', () => {
    expect(s.ternaryFromVote('+1 AFFIRM')).toBe(1);
    expect(s.ternaryFromVote('NEEDS-EVIDENCE')).toBe(0);
    expect(s.ternaryFromVote('REJECT')).toBe(-1);
    expect(s.ternaryFromVote('whatever')).toBe(0);
    expect(s.ternaryToVote(0)).toBe('NEEDS-EVIDENCE');
  });
  test('Kleene AND/OR/NOT truth table', () => {
    expect(s.tAnd(1, 1)).toBe(1); expect(s.tAnd(1, 0)).toBe(0); expect(s.tAnd(0, -1)).toBe(-1);
    expect(s.tOr(-1, -1)).toBe(-1); expect(s.tOr(-1, 0)).toBe(0); expect(s.tOr(0, 1)).toBe(1);
    expect(s.tNot(1)).toBe(-1); expect(s.tNot(0)).toBe(0); expect(s.tNot(-1)).toBe(1);
  });
  test('consensus needs 2 affirms, 0 unknown, 0 reject', () => {
    expect(s.ternaryConsensus(['+1 AFFIRM', '+1 AFFIRM']).value).toBe(1);
    expect(s.ternaryConsensus(['+1 AFFIRM']).value).toBe(0);
    expect(s.ternaryConsensus(['+1 AFFIRM', '+1 AFFIRM', 'NEEDS-EVIDENCE']).value).toBe(0);
    expect(s.ternaryConsensus(['+1 AFFIRM', '+1 AFFIRM', 'REJECT']).value).toBe(-1);
  });
});

describe('living dispatcher', () => {
  test('dispatches only with a capability; cross-worker denied', async () => {
    const d = new s.LivingDispatcher();
    d.register('W09', async (payload) => ({ echo: payload }));
    const ok = await d.dispatch({ worker: 'W09', action: 'sophia:chat',
      token: tokenFor('W09', 'sophia:chat'), secret: SECRET, now: NOW, payload: 'hi' });
    expect(ok.ok).toBe(true); expect(ok.result.echo).toBe('hi');
    const cross = await d.dispatch({ worker: 'W09', action: 'sophia:chat',
      token: tokenFor('W04', 'docs:read'), secret: SECRET, now: NOW, payload: 'hi' });
    expect(cross.ok).toBe(false);
    const noToken = await d.dispatch({ worker: 'W09', action: 'sophia:chat', secret: SECRET, now: NOW });
    expect(noToken.ok).toBe(false);
    expect(d.health(NOW).stats.completed).toBe(1);
    expect(d.health(NOW).stats.denied).toBe(2);
  });
  test('retries are bounded and failures dead-letter; heartbeat tracks liveness', async () => {
    const d = new s.LivingDispatcher({ maxRetries: 2 });
    let calls = 0;
    d.register('W10', async () => { calls += 1; throw new Error('boom'); });
    const v = await d.dispatch({ worker: 'W10', action: 'browser:extract',
      token: tokenFor('W10', 'browser:extract'), secret: SECRET, now: NOW });
    expect(v.ok).toBe(false); expect(v.attempts).toBe(3); expect(calls).toBe(3);
    expect(d.deadLetters).toHaveLength(1);
    expect(d.heartbeat('W10', NOW).ok).toBe(true);
    expect(d.health(NOW + 1000).workers.W10.alive).toBe(true);
    expect(d.health(NOW + 3600000).workers.W10.alive).toBe(false);
    expect(d.heartbeat('W99', NOW).ok).toBe(false);
  });
});

describe('HMAC evidence for W03', () => {
  test('sign/verify roundtrip; tamper and wrong secret fail', () => {
    const record = { worker: 'W03', fileId: 'f1', ownerId: 'zachary', sha256: 'abc' };
    const signed = s.signEvidence(record, SECRET);
    expect(s.verifyEvidence(signed, SECRET).ok).toBe(true);
    expect(s.verifyEvidence({ ...signed, ownerId: 'mallory' }, SECRET).ok).toBe(false);
    expect(s.verifyEvidence(signed, 'other-secret-at-least-16').ok).toBe(false);
    expect(() => s.signEvidence(record, 'short')).toThrow();
  });
  test('evidence chain verifies and detects reordering', () => {
    const chained = s.chainEvidence([{ fileId: 'a' }, { fileId: 'b' }, { fileId: 'c' }], SECRET);
    expect(chained.count).toBe(3);
    expect(s.verifyEvidenceChain(chained.records, SECRET).ok).toBe(true);
    const reordered = [chained.records[1], chained.records[0], chained.records[2]];
    expect(s.verifyEvidenceChain(reordered, SECRET).ok).toBe(false);
  });
});

describe('ReDoS safeFilter', () => {
  test('filters by field; dangerous pattern rejected before scanning', () => {
    const items = [{ name: 'alpha' }, { name: 'beta' }, { name: 'alphabet' }];
    const v = s.safeFilter(items, { field: 'name', pattern: '^alpha' });
    expect(v.ok).toBe(true); expect(v.items).toHaveLength(2); expect(v.scanned).toBe(3);
    expect(s.safeFilter(items, { field: 'name', pattern: '(a+)+$' }).ok).toBe(false);
  });
  test('item and value bounds are enforced', () => {
    const items = Array.from({ length: 50 }, (_, i) => ({ name: 'x' + i }));
    const v = s.safeFilter(items, { field: 'name', pattern: 'x', maxItems: 10 });
    expect(v.scanned).toBe(10); expect(v.truncated).toBe(true);
    const big = s.safeFilter([{ name: 'a'.repeat(20000) }], { field: 'name', pattern: 'a' });
    expect(big.items).toHaveLength(0);
  });
});

describe('IndexedDB 28.8MB budget', () => {
  test('budget is exactly floor(28.8 MiB) bytes', () => {
    expect(s.IDB_BUDGET_BYTES).toBe(30198988);
  });
  test('LRU eviction plan respects protected entries', () => {
    const entries = [
      { key: 'old', bytes: 600, lastAccessAt: 1 },
      { key: 'keep', bytes: 600, lastAccessAt: 2, protected: true },
      { key: 'new', bytes: 600, lastAccessAt: 3 },
    ];
    const plan = s.planEviction(entries, 600, 1800);
    expect(plan.evict).toEqual(['old']); expect(plan.fits).toBe(true);
    const impossible = s.planEviction(entries, 5000, 1800);
    expect(impossible.fits).toBe(false);
  });
  test('BudgetedStore evicts LRU, rejects oversized, tracks bytes', () => {
    const store = new s.BudgetedStore({ budgetBytes: 200 });
    expect(store.put('a', 'x'.repeat(80), { now: 1 }).ok).toBe(true);
    expect(store.put('b', 'y'.repeat(80), { now: 2 }).ok).toBe(true);
    const third = store.put('c', 'z'.repeat(80), { now: 3 });
    expect(third.ok).toBe(true); expect(third.evicted).toContain('a');
    expect(store.get('a')).toBeUndefined();
    expect(store.totalBytes()).toBeLessThanOrEqual(200);
    expect(store.put('huge', 'q'.repeat(500)).reason).toBe('entry-exceeds-budget');
  });
  test('missing IndexedDB is NEEDS-EVIDENCE, not a silent fallback', () => {
    expect(s.createIndexedDbStore({})).toMatchObject({ ok: false, status: 'NEEDS-EVIDENCE' });
    expect(s.createIndexedDbStore({ indexedDB: { open: () => ({}) } }).budgetBytes).toBe(30198988);
  });
});

describe('CLS fix: contain layout', () => {
  test('box style contains layout and reserves aspect ratio', () => {
    const box = s.clsSafeBox({ width: 16, height: 9, minHeightPx: 180 });
    expect(box.contain).toMatch(/layout/);
    expect(box.aspectRatio).toBe('16 / 9');
    expect(box.minHeight).toBe('180px');
  });
  test('CSS rule includes contain, intrinsic size, aspect ratio', () => {
    const css = s.clsSafeCss('.embed', { intrinsicHeightPx: 240 });
    expect(css).toMatch(/contain: layout/);
    expect(css).toMatch(/contain-intrinsic-size: auto 240px/);
    expect(css).toMatch(/aspect-ratio: 16 \/ 9/);
  });
});

describe('storage migration', () => {
  test('v1 migrates to v3 with private visibility and ternary UNKNOWN', () => {
    const v1 = { schemaVersion: 1, entries: { f1: { name: 'a' }, f2: { name: 'b', visibility: 'internal' } } };
    const v = s.migrateStorage(v1);
    expect(v.ok).toBe(true); expect(v.from).toBe(1); expect(v.to).toBe(3);
    expect(v.snapshot.entries.f1.visibility).toBe('private');
    expect(v.snapshot.entries.f2.visibility).toBe('internal');
    expect(v.snapshot.entries.f1.ternaryVote).toBe(0);
    expect(v1.schemaVersion).toBe(1); // input untouched
    expect(v.beforeChecksum).not.toBe(v.afterChecksum);
  });
  test('migration is idempotent at latest version', () => {
    const v3 = { schemaVersion: 3, entries: { f1: { visibility: 'private', ternaryVote: 1 } } };
    const v = s.migrateStorage(v3);
    expect(v.ok).toBe(true); expect(v.idempotent).toBe(true);
    expect(v.snapshot.entries.f1.ternaryVote).toBe(1);
    const again = s.migrateStorage(v.snapshot);
    expect(again.afterChecksum).toBe(v.afterChecksum);
  });
  test('unknown and downgrade versions are denied', () => {
    expect(s.migrateStorage({ schemaVersion: 99, entries: {} }).ok).toBe(false);
    expect(s.migrateStorage({ schemaVersion: 3, entries: {} }, 1).ok).toBe(false);
    expect(s.migrateStorage(null).ok).toBe(false);
  });
});
