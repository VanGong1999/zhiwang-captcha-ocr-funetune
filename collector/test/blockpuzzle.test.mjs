import test from 'node:test';
import assert from 'node:assert/strict';
import { parseBlockPuzzlePayload } from '../lib/blockpuzzle.mjs';

const PNG = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAFgwJ/lk0fWQAAAABJRU5ErkJggg==';

test('parses valid payload and strips base64 fields', () => {
  const r = parseBlockPuzzlePayload({
    code: '0', success: true, message: null,
    data: { originalImageBase64: PNG, jigsawImageBase64: PNG, token: 't1', secretKey: 'k1', ident: 'abc', captchaId: 'cid' },
  });
  assert.equal(r.bg.length, Buffer.from(PNG, 'base64').length);
  assert.equal(r.piece.length, Buffer.from(PNG, 'base64').length);
  assert.deepEqual(r.data, { token: 't1', secretKey: 'k1', ident: 'abc', captchaId: 'cid' });
});

test('rejects non-zero code', () => {
  assert.throws(() => parseBlockPuzzlePayload({ code: '1', message: 'busy' }), /code=1/);
});

test('rejects missing or non-PNG image', () => {
  assert.throws(() => parseBlockPuzzlePayload({ code: '0', data: { originalImageBase64: PNG } }), /jigsawImageBase64/);
  assert.throws(() => parseBlockPuzzlePayload({ code: '0', data: { originalImageBase64: Buffer.from('x').toString('base64'), jigsawImageBase64: PNG } }), /not a PNG/);
});
