import test from 'node:test';
import assert from 'node:assert/strict';
import { indexCaptchaImages, assertValidCaptchaImages, collectTencent } from '../lib/tencent.mjs';

const PNG = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAFgwJ/lk0fWQAAAABJRU5ErkJggg==', 'base64');
const JPEG = Buffer.concat([Buffer.from([0xff, 0xd8, 0xff, 0xe0]), Buffer.alloc(8)]);

test('sorts by img_index and assigns sequential files', () => {
  const items = [
    { url: 'https://turing.captcha.qcloud.com/cap_union_new_getcapbysig?img_index=1&image=abc&sess=s1', contentType: 'image/png', buffer: Buffer.from('b') },
    { url: 'https://turing.captcha.qcloud.com/cap_union_new_getcapbysig?img_index=0&image=abc&sess=s1', contentType: 'image/png', buffer: Buffer.from('a') },
  ];
  const out = indexCaptchaImages(items);
  assert.deepEqual(out.map(i => i.file), ['img0.png', 'img1.png']);
  assert.deepEqual(out.map(i => i.imgIndex), [0, 1]);
  assert.equal(out[0].params.sess, 's1');
});

test('falls back to capture order when img_index missing', () => {
  const out = indexCaptchaImages([
    { url: 'https://x/getcapbysig?a=1', contentType: 'image/jpeg', buffer: Buffer.from('x') },
    { url: 'https://x/getcapbysig?a=2', contentType: 'image/png', buffer: Buffer.from('y') },
  ]);
  assert.deepEqual(out.map(i => i.file), ['img0.jpg', 'img1.png']);
});

test('sniffs JPEG bytes even when content-type claims png', () => {
  const jpeg = Buffer.concat([Buffer.from([0xff, 0xd8, 0xff, 0xe0]), Buffer.alloc(8)]);
  const out = indexCaptchaImages([
    { url: 'https://x/getcapbysig?img_index=1', contentType: 'image/png', buffer: jpeg },
  ]);
  assert.equal(out[0].file, 'img0.jpg');
});

test('validates captcha images and rejects error bodies', () => {
  assert.doesNotThrow(() => assertValidCaptchaImages([
    { status: 200, contentType: 'image/png', buffer: PNG },
    { status: 200, contentType: 'image/jpeg', buffer: JPEG },
  ]));
  assert.throws(
    () => assertValidCaptchaImages([{ status: 200, contentType: 'text/html', buffer: Buffer.from('<html>denied') }]),
    /not an image/
  );
  assert.throws(
    () => assertValidCaptchaImages([{ status: 429, contentType: 'image/png', buffer: PNG }]),
    /status 429/
  );
  assert.throws(
    () => assertValidCaptchaImages([{ status: 200, contentType: 'image/png', buffer: PNG }], [{ error: 'socket hang up' }]),
    /capture failed.*socket hang up/
  );
  assert.throws(
    () => assertValidCaptchaImages([], [{ error: 'socket hang up' }]),
    /no cap_union_new_getcapbysig image captured.*socket hang up/
  );
});

test('collectTencent honors a single timeout budget across steps', async () => {
  const timeouts = [];
  const delay = (ms) => new Promise((r) => setTimeout(r, ms));
  const page = {
    on() {},
    goto: async (url, opts) => {
      timeouts.push(opts.timeout);
      await delay(Math.min(opts.timeout, 120));
    },
    waitForFunction: async (fn, arg, opts) => {
      timeouts.push(opts.timeout);
      await delay(Math.min(opts.timeout, 120));
    },
    evaluate: async () => {},
    url: () => 'https://login.cnki.net/',
  };
  const context = { newPage: async () => page, close: async () => {} };
  const browser = { newContext: async () => context };
  const t0 = Date.now();
  await assert.rejects(
    collectTencent({ browser, outDir: '/tmp/unused-cnki-test', timeoutMs: 300 }),
    /no cap_union_new_getcapbysig image captured/
  );
  const elapsed = Date.now() - t0;
  assert.ok(elapsed < 700, `elapsed ${elapsed}ms exceeded single budget`);
  assert.ok(timeouts[1] < timeouts[0], `timeouts not shrinking: ${timeouts.join(',')}`);
});
