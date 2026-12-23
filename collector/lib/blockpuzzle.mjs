import fs from 'node:fs';
import path from 'node:path';
import {
  DESKTOP_UA,
  nowStamp,
  shortId,
  sha256,
  isPng,
  pngSize,
  ensureDir,
  writeJson,
  makeChallengeDir,
} from './util.mjs';

export const BLOCKPUZZLE_ENTRY_URL = 'https://kns.cnki.net/kns8s/defaultresult/index?kw=test';

export function parseBlockPuzzlePayload(json) {
  if (!json || String(json.code) !== '0') {
    const msg = json && json.message ? ` ${json.message}` : '';
    throw new Error(`verify-api/get returned code=${json?.code}${msg}`);
  }
  const data = json.data || {};
  if (typeof data.originalImageBase64 !== 'string' || !data.originalImageBase64) {
    throw new Error('missing originalImageBase64');
  }
  if (typeof data.jigsawImageBase64 !== 'string' || !data.jigsawImageBase64) {
    throw new Error('missing jigsawImageBase64');
  }
  const bg = Buffer.from(data.originalImageBase64, 'base64');
  const piece = Buffer.from(data.jigsawImageBase64, 'base64');
  if (!isPng(bg)) throw new Error('originalImageBase64 is not a PNG');
  if (!isPng(piece)) throw new Error('jigsawImageBase64 is not a PNG');
  const { originalImageBase64, jigsawImageBase64, ...rest } = data;
  return { data: rest, bg, piece };
}

const dim = (size) => (size ? `${size.width}x${size.height}` : '?');

export async function collectBlockPuzzle({ browser, outDir, timeoutMs = 25000 }) {
  const started = new Date();
  const context = await browser.newContext({
    userAgent: DESKTOP_UA,
    locale: 'zh-CN',
    viewport: { width: 1280, height: 800 },
  });
  try {
    const page = await context.newPage();
    const respPromise = page.waitForResponse(
      (r) => r.request().method() === 'POST' && r.url().includes('/verify-api/get') && r.status() === 200,
      { timeout: timeoutMs }
    );
    await page
      .goto(BLOCKPUZZLE_ENTRY_URL, { waitUntil: 'domcontentloaded', timeout: timeoutMs })
      .catch(() => {});
    const resp = await respPromise;
    const req = resp.request();
    const requestPayload = JSON.parse(req.postData() || '{}');
    const json = await resp.json();
    const { data, bg, piece } = parseBlockPuzzlePayload(json);

    const pageUrl = page.url() === 'about:blank' ? req.headers()['referer'] || '' : page.url();
    const stamp = nowStamp(started);
    const id = shortId(requestPayload.captchaId || data.captchaId || data.token || '');
    const relDir = makeChallengeDir('blockpuzzle', stamp, id);
    const dir = path.join(outDir, relDir);
    ensureDir(dir);

    fs.writeFileSync(path.join(dir, 'bg.png'), bg);
    fs.writeFileSync(path.join(dir, 'piece.png'), piece);

    const bgSize = pngSize(bg);
    const pieceSize = pngSize(piece);
    const meta = {
      type: 'blockpuzzle',
      collectedAt: started.toISOString(),
      pageUrl,
      request: requestPayload,
      response: {
        code: json.code,
        message: json.message ?? null,
        success: json.success ?? null,
        data,
      },
      images: {
        bg: { file: 'bg.png', bytes: bg.length, sha256: sha256(bg), ...(bgSize || {}) },
        piece: { file: 'piece.png', bytes: piece.length, sha256: sha256(piece), ...(pieceSize || {}) },
      },
    };
    writeJson(path.join(dir, 'meta.json'), meta);

    return {
      type: 'blockpuzzle',
      collectedAt: meta.collectedAt,
      dir: relDir,
      files: ['bg.png', 'piece.png', 'meta.json'],
      captchaId: requestPayload.captchaId ?? data.captchaId ?? null,
      ident: requestPayload.ident ?? null,
      sha256: { 'bg.png': meta.images.bg.sha256, 'piece.png': meta.images.piece.sha256 },
      summary: `bg=${dim(bgSize)} piece=${dim(pieceSize)}`,
    };
  } finally {
    await context.close().catch(() => {});
  }
}
