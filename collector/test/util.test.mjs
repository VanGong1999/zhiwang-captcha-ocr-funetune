import test from 'node:test';
import assert from 'node:assert/strict';
import { sha256, pngSize, nowStamp, shortId, imageExt, isPng, makeChallengeDir, sniffImageExt, imageSize } from '../lib/util.mjs';

const PNG_1x1 = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAFgwJ/lk0fWQAAAABJRU5ErkJggg==', 'base64');

test('sha256 known vector', () => {
  assert.equal(sha256(Buffer.from('abc')), 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
});

test('pngSize reads PNG IHDR', () => {
  assert.deepEqual(pngSize(PNG_1x1), { width: 1, height: 1 });
  assert.equal(pngSize(Buffer.from('not an image')), null);
});

test('isPng checks signature', () => {
  assert.equal(isPng(PNG_1x1), true);
  assert.equal(isPng(Buffer.from('GIF89a')), false);
});

test('nowStamp formats local date parts', () => {
  assert.deepEqual(nowStamp(new Date(2026, 11, 19, 15, 5, 12)), { dateDir: '2026-12-19', timeDir: '150512' });
});

test('shortId extracts uuid prefix and falls back to hex', () => {
  assert.equal(shortId('937edf2e-c165-497a-b866-159e27edc37b'), '937edf2e');
  assert.match(shortId(''), /^[0-9a-f]{8}$/);
});

test('imageExt maps content types', () => {
  assert.equal(imageExt('image/png'), 'png');
  assert.equal(imageExt('image/jpeg; charset=x'), 'jpg');
  assert.equal(imageExt('image/webp'), 'webp');
  assert.equal(imageExt('application/json'), 'bin');
});

test('makeChallengeDir builds rel path', () => {
  assert.equal(makeChallengeDir('blockpuzzle', { dateDir: '2026-12-19', timeDir: '150512' }, '937edf2e'), 'blockpuzzle/2026-12-19/150512_937edf2e');
});

test('sniffImageExt detects magic bytes', () => {
  assert.equal(sniffImageExt(PNG_1x1), 'png');
  assert.equal(sniffImageExt(Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0, 0, 0, 0])), 'jpg');
  assert.equal(sniffImageExt(Buffer.from('RIFF0000WEBP')), 'webp');
  assert.equal(sniffImageExt(Buffer.from('GIF89a')), 'gif');
  assert.equal(sniffImageExt(Buffer.from('nope')), 'bin');
});

test('imageSize reads JPEG SOF and non-images return null', () => {
  const jpeg = Buffer.from([0xff, 0xd8, 0xff, 0xc0, 0x00, 0x11, 0x08, 0x00, 0x01, 0x00, 0x02, 0x03, 0, 0, 0, 0, 0, 0, 0]);
  assert.deepEqual(imageSize(jpeg), { width: 2, height: 1 });
  assert.deepEqual(imageSize(PNG_1x1), { width: 1, height: 1 });
  assert.equal(imageSize(Buffer.from('nope')), null);
});
