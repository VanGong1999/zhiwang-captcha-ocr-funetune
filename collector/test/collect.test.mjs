import test from 'node:test';
import assert from 'node:assert/strict';
import { ensureBrowser, parseArgs } from '../collect.mjs';

test('parseArgs defaults to a 10-second interval for every captcha type', () => {
  const opts = parseArgs([]);
  assert.equal(opts.interval, 10);
  assert.equal(opts.clickwordInterval, 10);
  assert.equal(opts.charwordInterval, 10);
  assert.deepEqual(opts.skip, []);
});

test('parseArgs parses comma-separated --skip types', () => {
  assert.deepEqual(parseArgs(['--skip', 'blockpuzzle']).skip, ['blockpuzzle']);
  assert.deepEqual(parseArgs(['--skip', 'blockpuzzle,tencent']).skip, ['blockpuzzle', 'tencent']);
});

test('ensureBrowser reuses connected browser', async () => {
  const live = { isConnected: () => true };
  const got = await ensureBrowser(
    live,
    async () => {
      throw new Error('should not launch');
    },
    () => {}
  );
  assert.equal(got, live);
});

test('ensureBrowser relaunches when disconnected', async () => {
  const calls = [];
  const dead = {
    isConnected: () => false,
    close: async () => {
      calls.push('close');
    },
  };
  const fresh = { isConnected: () => true };
  const logs = [];
  const got = await ensureBrowser(
    dead,
    async () => {
      calls.push('launch');
      return fresh;
    },
    (m) => logs.push(m)
  );
  assert.equal(got, fresh);
  assert.deepEqual(calls, ['close', 'launch']);
  assert.ok(logs.some((l) => /relaunch/.test(l)));
});
