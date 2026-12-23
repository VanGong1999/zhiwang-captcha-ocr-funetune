import test from 'node:test';
import assert from 'node:assert/strict';
import { SlidingWindowLimiter } from '../lib/rate-limit.mjs';

test('allows requests immediately when empty and enforces min gap', () => {
  const limiter = new SlidingWindowLimiter({ windowMs: 62000, max: 10, minGapMs: 6100 });
  assert.equal(limiter.waitMs(0), 0);
  assert.equal(limiter.tryAcquire(0), true);
  assert.equal(limiter.waitMs(1000), 5100);
  assert.equal(limiter.tryAcquire(1000), false);
  assert.equal(limiter.tryAcquire(6100), true);
});

test('caps attempts per sliding window and releases expired slots', () => {
  const limiter = new SlidingWindowLimiter({ windowMs: 62000, max: 10, minGapMs: 6100 });
  for (let i = 0; i < 10; i++) assert.equal(limiter.tryAcquire(i * 6100), true, `acquire ${i}`);
  assert.equal(limiter.waitMs(61000), 1000);
  assert.equal(limiter.tryAcquire(61000), false);
  assert.equal(limiter.waitMs(62000), 0);
  assert.equal(limiter.tryAcquire(62000), true);
});
