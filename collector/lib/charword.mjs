import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import {
  DESKTOP_UA,
  nowStamp,
  shortId,
  sha256,
  sniffImageExt,
  imageSize,
  ensureDir,
  writeJson,
  makeChallengeDir,
} from './util.mjs';

export const CHARWORD_BASE_URL = 'https://kns.cnki.net/verify/home';

export function charWordEntryUrl() {
  const params = new URLSearchParams({
    captchaType: 'charWord',
    ident: 'd3624d',
    captchaId: crypto.randomUUID(),
    returnUrl: '',
  });
  return `${CHARWORD_BASE_URL}?${params.toString()}`;
}

export function parseCharWordPayload(json) {
  if (!json || String(json.code) !== '0') {
    const msg = json && json.message ? ` ${json.message}` : '';
    throw new Error(`verify-api/get returned code=${json?.code}${msg}`);
  }
  const data = json.data || {};
  if (typeof data.originalImageBase64 !== 'string' || !data.originalImageBase64) {
    throw new Error('missing originalImageBase64');
  }
  const image = Buffer.from(data.originalImageBase64, 'base64');
  const ext = sniffImageExt(image);
  if (ext !== 'png' && ext !== 'jpg') {
    throw new Error('originalImageBase64 is not a PNG or JPEG');
  }
  const { originalImageBase64, jigsawImageBase64, ...rest } = data;
  return { data: rest, image, ext };
}

const dim = (size) => (size ? `${size.width}x${size.height}` : '?');

export async function collectCharWord({ browser, outDir, timeoutMs = 25000 }) {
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
      .goto(charWordEntryUrl(), { waitUntil: 'domcontentloaded', timeout: timeoutMs })
      .catch(() => {});
    const resp = await respPromise;
    const req = resp.request();
    const requestPayload = JSON.parse(req.postData() || '{}');
    if (requestPayload.captchaType && requestPayload.captchaType !== 'charWord') {
      throw new Error(`unexpected captchaType ${requestPayload.captchaType}`);
    }
    const json = await resp.json();
    const { data, image, ext } = parseCharWordPayload(json);

    const pageUrl = page.url() === 'about:blank' ? (req.headers()['referer'] || '') : page.url();
    const stamp = nowStamp(started);
    const id = shortId(requestPayload.captchaId || data.captchaId || data.token || '');
    const relDir = makeChallengeDir('charword', stamp, id);
    const dir = path.join(outDir, relDir);
    ensureDir(dir);

    const imageFile = `image.${ext}`;
    fs.writeFileSync(path.join(dir, imageFile), image);
    const size = imageSize(image);
    const meta = {
      type: 'charword',
      captchaType: 'charWord',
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
        bg: { file: imageFile, bytes: image.length, sha256: sha256(image), ...(size || {}) },
      },
    };
    writeJson(path.join(dir, 'meta.json'), meta);

    return {
      type: 'charword',
      collectedAt: meta.collectedAt,
      dir: relDir,
      files: [imageFile, 'meta.json'],
      captchaId: requestPayload.captchaId ?? null,
      ident: requestPayload.ident ?? null,
      sha256: { [imageFile]: meta.images.bg.sha256 },
      summary: `image=${dim(size)} ext=${ext}`,
    };
  } finally {
    await context.close().catch(() => {});
  }
}
