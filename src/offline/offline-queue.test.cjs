'use strict';
const { OfflineQueue, MemoryStore, backoff } = require('./offline-queue');
const response = status => ({ status, ok: status >= 200 && status < 300 });
function harness(fetcher, now = () => 10000, options = {}) {
  const store = new MemoryStore();
  const queue = new OfflineQueue({ store, fetcher, now, options: { baseDelayMs: 100, maxDelayMs: 1000, ...options } });
  return { store, queue };
}
describe('HeavenzFire offline queue', () => {
  test('rejects unsafe methods and non-HTTP protocols', async () => {
    const { queue } = harness(async () => response(204));
    await expect(queue.enqueue({ url: 'https://example.test', method: 'GET' })).rejects.toThrow('Unsafe queue method');
    await expect(queue.enqueue({ url: 'javascript:alert(1)' })).rejects.toThrow('Only HTTP(S)');
  });
  test('persists payload and idempotency key before network attempt', async () => {
    const { queue, store } = harness(async () => response(204));
    const item = await queue.enqueue({ url: 'https://api.test/events', body: { event: 'offline' }, idempotencyKey: 'event-001' });
    expect(await store.get(item.id)).toMatchObject({ status: 'pending', body: '{"event":"offline"}', headers: { 'Idempotency-Key': 'event-001' } });
  });
  test('replays FIFO and removes acknowledged operations', async () => {
    const seen = [], { queue, store } = harness(async (_url, init) => { seen.push(init.headers['Idempotency-Key']); return response(201); });
    await queue.enqueue({ url: 'https://api.test/a', idempotencyKey: 'a' });
    await queue.enqueue({ url: 'https://api.test/b', idempotencyKey: 'b' });
    expect(await queue.flush()).toMatchObject({ attempted: 2, delivered: 2 });
    expect(seen).toEqual(['a', 'b']); expect(await store.all()).toHaveLength(0);
  });
  test('retries transient failures with bounded backoff', async () => {
    let now = 10000;
    const { queue, store } = harness(async () => { throw new Error('network down'); }, () => now);
    const item = await queue.enqueue({ url: 'https://api.test/write' });
    expect(await queue.flush()).toMatchObject({ retried: 1 });
    const after = await store.get(item.id);
    expect(after).toMatchObject({ status: 'pending', attempts: 1 }); expect(after.nextAttemptAt).toBeGreaterThan(now);
    now = after.nextAttemptAt; expect(await queue.flush()).toMatchObject({ retried: 1 });
  });
  test('quarantines 409/412 for explicit reconciliation', async () => {
    const { queue, store } = harness(async () => response(409));
    const item = await queue.enqueue({ url: 'https://api.test/resource' });
    expect(await queue.flush()).toMatchObject({ conflicts: 1, delivered: 0 });
    expect((await store.get(item.id)).status).toBe('conflict');
    await expect(queue.resolveConflict(item.id, { action: 'retry' })).resolves.toMatchObject({ status: 'pending' });
  });
  test('retains permanent 4xx failures as dead letters', async () => {
    const { queue, store } = harness(async () => response(422));
    const item = await queue.enqueue({ url: 'https://api.test/write' });
    expect(await queue.flush()).toMatchObject({ dead: 1 });
    expect((await store.get(item.id)).status).toBe('dead');
  });
  test('stops after configured retry budget', async () => {
    let now = 1000;
    const { queue, store } = harness(async () => { throw new Error('offline'); }, () => now, { maxAttempts: 2 });
    const item = await queue.enqueue({ url: 'https://api.test/write' });
    await queue.flush(); now = (await store.get(item.id)).nextAttemptAt; await queue.flush();
    expect(await store.get(item.id)).toMatchObject({ status: 'dead', attempts: 2 });
  });
  test('prevents simultaneous flush loops', async () => {
    let release; const gate = new Promise(resolve => { release = resolve; });
    const { queue } = harness(async () => { await gate; return response(204); });
    await queue.enqueue({ url: 'https://api.test/write' });
    const first = queue.flush(); await Promise.resolve();
    expect(await queue.flush()).toMatchObject({ skipped: true });
    release(); await first;
  });
  test('uses deterministic capped retry delay', () => {
    expect(backoff(1, 100, 500)).toBeGreaterThanOrEqual(80);
    expect(backoff(20, 100, 500)).toBeLessThanOrEqual(500);
  });
});
