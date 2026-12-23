import test from 'node:test';
import assert from 'node:assert/strict';
import { parseCharWordPayload, charWordEntryUrl } from '../lib/charword.mjs';

const JPEG_B64 = Buffer.from([
  0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01,
  0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00,
]).toString('base64');

test('charWordEntryUrl requests charWord with a random captchaId', () => {
  const a = new URL(charWordEntryUrl());
  const b = new URL(charWordEntryUrl());
  assert.equal(a.searchParams.get('captchaType'), 'charWord');
  assert.ok(a.searchParams.get('captchaId'));
  assert.notEqual(a.searchParams.get('captchaId'), b.searchParams.get('captchaId'));
});

test('parses valid charWord payload and detects JPEG', () => {
  const r = parseCharWordPayload({
    code: '0', success: true, message: null,
    data: { originalImageBase64: JPEG_B64, jigsawImageBase64: null, token: 't1', secretKey: 'k1' },
  });
  assert.equal(r.ext, 'jpg');
  assert.equal(r.image.length, Buffer.from(JPEG_B64, 'base64').length);
  assert.deepEqual(r.data, { token: 't1', secretKey: 'k1' });
});

test('rejects bad charWord payloads', () => {
  assert.throws(() => parseCharWordPayload({ code: '1', message: 'busy' }), /code=1/);
  assert.throws(() => parseCharWordPayload({ code: '0', data: {} }), /originalImageBase64/);
  assert.throws(
    () => parseCharWordPayload({ code: '0', data: { originalImageBase64: Buffer.from('not image').toString('base64') } }),
    /not a PNG or JPEG/
  );
});
