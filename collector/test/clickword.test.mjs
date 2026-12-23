import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  DETAIL_URLS,
  parseClickWordPayload,
  collectClickWord,
} from '../lib/clickword.mjs';

const PNG_B64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAFgwJ/lk0fWQAAAABJRU5ErkJggg==';
const PNG = Buffer.from(PNG_B64, 'base64');

test('DETAIL_URLS contains the 5 provided detail pages', () => {
  assert.equal(DETAIL_URLS.length, 5);
  assert.ok(DETAIL_URLS.every((u) => u.startsWith('https://kns.cnki.net/kcms/detail/detail.aspx?')));
});

test('parses valid clickWord payload and strips base64 field', () => {
  const r = parseClickWordPayload({
    code: '0', success: true, message: null,
    data: { originalImageBase64: PNG_B64, wordList: ['这', '背', '放'], secretKey: 'k', token: 't' },
  });
  assert.equal(r.image.length, PNG.length);
  assert.deepEqual(r.data, { wordList: ['这', '背', '放'], secretKey: 'k', token: 't' });
});

test('rejects bad clickWord payloads', () => {
  assert.throws(() => parseClickWordPayload({ code: '1', message: 'busy' }), /code=1/);
  assert.throws(() => parseClickWordPayload({ code: '0', data: { originalImageBase64: PNG_B64 } }), /wordList/);
  assert.throws(
    () => parseClickWordPayload({ code: '0', data: { originalImageBase64: Buffer.from('x').toString('base64'), wordList: ['a'] } }),
    /not a PNG/
  );
});

test('collectClickWord refuses to run without login cookies', async () => {
  await assert.rejects(
    collectClickWord({ browser: {}, outDir: '/tmp/unused', cookies: [], detailUrl: DETAIL_URLS[0] }),
    /missing CNKI login cookies/
  );
});

test('collectClickWord reports expired login when redirected to login page', async () => {
  const page = {
    goto: async () => {},
    url: () => 'https://login.cnki.net/login?returnUrl=http%3A%2F%2Fkns.cnki.net%2F',
    waitForResponse: () => new Promise((_, rej) => setTimeout(() => rej(new Error('Timeout 25000ms exceeded')), 50)),
  };
  const context = { addCookies: async () => {}, newPage: async () => page, close: async () => {} };
  const browser = { newContext: async () => context };
  await assert.rejects(
    collectClickWord({
      browser,
      outDir: '/tmp/unused',
      cookies: [{ name: 'Ecp_LoginStuts', value: 'x', domain: '.cnki.net', path: '/' }],
      detailUrl: DETAIL_URLS[0],
      timeoutMs: 300,
    }),
    /not logged in/
  );
});

test('collectClickWord saves image and metadata', async () => {
  const outDir = fs.mkdtempSync(path.join(os.tmpdir(), 'cnki-cw-'));
  const payload = {
    code: '0', success: true, message: null,
    data: { originalImageBase64: PNG_B64, wordList: ['这', '背', '放'], secretKey: 'k', token: 't' },
  };
  const fakeResp = {
    request: () => ({
      postData: () => JSON.stringify({ captchaType: 'clickWord', clientUid: null, ident: 'abc', captchaId: 'captcha-1234', ts: 1 }),
      headers: () => ({ referer: 'https://kns.cnki.net/verify/home?captchaType=clickWord' }),
    }),
    json: async () => payload,
  };
  const page = {
    goto: async () => {},
    url: () => 'https://kns.cnki.net/verify/home?captchaType=clickWord&ident=abc',
    waitForResponse: async () => fakeResp,
  };
  const added = [];
  const context = { addCookies: async (c) => { added.push(...c); }, newPage: async () => page, close: async () => {} };
  const browser = { newContext: async () => context };
  try {
    const rec = await collectClickWord({
      browser, outDir,
      cookies: [{ name: 'Ecp_LoginStuts', value: 'x', domain: '.cnki.net', path: '/' }],
      detailUrl: DETAIL_URLS[0],
      timeoutMs: 5000,
    });
    assert.equal(rec.type, 'clickword');
    assert.deepEqual(rec.wordList, ['这', '背', '放']);
    assert.equal(added.length, 1);
    const dir = path.join(outDir, rec.dir);
    assert.ok(fs.existsSync(path.join(dir, 'image.png')));
    const meta = JSON.parse(fs.readFileSync(path.join(dir, 'meta.json'), 'utf8'));
    assert.equal(meta.detailUrl, DETAIL_URLS[0]);
    assert.deepEqual(meta.response.data.wordList, ['这', '背', '放']);
    assert.equal(meta.response.data.originalImageBase64, undefined);
    assert.equal(meta.images.bg.width, 1);
    assert.equal(meta.images.bg.height, 1);
  } finally {
    fs.rmSync(outDir, { recursive: true, force: true });
  }
});
