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

export const DETAIL_URLS = [
  'https://kns.cnki.net/kcms/detail/detail.aspx?dbcode=CJFD&filename=FASD202609030&dbname=CJFDLAST2026',
  'https://kns.cnki.net/kcms/detail/detail.aspx?dbcode=CJFD&filename=ZXDT202604001&dbname=CJFDLAST2026',
  'https://kns.cnki.net/kcms/detail/detail.aspx?dbcode=CJFD&filename=ZXDT202603004&dbname=CJFDLAST2026',
  'https://kns.cnki.net/kcms/detail/detail.aspx?dbcode=CMFD&filename=1025032406.nh&dbname=CMFDLAST2025',
  'https://kns.cnki.net/kcms/detail/detail.aspx?dbcode=CDFD&filename=1024636106.nh&dbname=CDFDLAST2024',
];

export function parseClickWordPayload(json) {
  if (!json || String(json.code) !== '0') {
    const msg = json && json.message ? ` ${json.message}` : '';
    throw new Error(`verify-api/get returned code=${json?.code}${msg}`);
  }
  const data = json.data || {};
  if (typeof data.originalImageBase64 !== 'string' || !data.originalImageBase64) {
    throw new Error('missing originalImageBase64');
  }
  if (!Array.isArray(data.wordList) || data.wordList.length === 0) {
    throw new Error('missing wordList');
  }
  if (data.wordList.some((w) => typeof w !== 'string' || !w)) {
    throw new Error('invalid wordList');
  }
  const image = Buffer.from(data.originalImageBase64, 'base64');
  if (!isPng(image)) throw new Error('originalImageBase64 is not a PNG');
  const { originalImageBase64, jigsawImageBase64, ...rest } = data;
  return { data: rest, image };
}

export async function collectClickWord({ browser, outDir, cookies, detailUrl, timeoutMs = 25000 }) {
  if (!Array.isArray(cookies) || cookies.length === 0) {
    throw new Error('missing CNKI login cookies (run: node extract-cookies.mjs)');
  }
  const started = new Date();
  const deadline = started.getTime() + timeoutMs;
  const context = await browser.newContext({
    userAgent: DESKTOP_UA,
    locale: 'zh-CN',
    viewport: { width: 1280, height: 800 },
  });
  try {
    await context.addCookies(cookies);
    const page = await context.newPage();
    const respWithTag = Promise.resolve(
      page.waitForResponse(
        (r) => r.request().method() === 'POST' && r.url().includes('/verify-api/get') && r.status() === 200,
        { timeout: Math.max(1, deadline - Date.now()) }
      )
    ).then(
      (r) => ({ ok: true, r }),
      (e) => ({ ok: false, e })
    );

    let navError = null;
    await page
      .goto(detailUrl, { waitUntil: 'domcontentloaded', timeout: Math.max(1, deadline - Date.now()) })
      .catch((e) => {
        navError = e;
      });

    if (page.url().includes('login.cnki.net')) {
      throw new Error('not logged in: CNKI login cookies missing or expired (run: node extract-cookies.mjs)');
    }

    const out = await respWithTag;
    if (!out.ok) {
      const hint = navError ? ` (navigation: ${navError.message})` : '';
      throw new Error(`no verify-api/get response from detail page${hint}: ${out.e.message}`);
    }
    const resp = out.r;
    const req = resp.request();
    const requestPayload = JSON.parse(req.postData() || '{}');
    if (requestPayload.captchaType && requestPayload.captchaType !== 'clickWord') {
      throw new Error(`unexpected captchaType ${requestPayload.captchaType} on detail page`);
    }
    const json = await resp.json();
    const { data, image } = parseClickWordPayload(json);

    const pageUrl = page.url() === 'about:blank' ? req.headers()['referer'] || '' : page.url();
    const stamp = nowStamp(started);
    const id = shortId(requestPayload.captchaId || data.captchaId || data.token || '');
    const relDir = makeChallengeDir('clickword', stamp, id);
    const dir = path.join(outDir, relDir);
    ensureDir(dir);

    fs.writeFileSync(path.join(dir, 'image.png'), image);
    const size = pngSize(image);
    const meta = {
      type: 'clickword',
      captchaType: 'clickWord',
      collectedAt: started.toISOString(),
      detailUrl,
      pageUrl,
      request: requestPayload,
      response: {
        code: json.code,
        message: json.message ?? null,
        success: json.success ?? null,
        data,
      },
      images: {
        bg: { file: 'image.png', bytes: image.length, sha256: sha256(image), ...(size || {}) },
      },
    };
    writeJson(path.join(dir, 'meta.json'), meta);

    return {
      type: 'clickword',
      collectedAt: meta.collectedAt,
      dir: relDir,
      files: ['image.png', 'meta.json'],
      captchaId: requestPayload.captchaId ?? null,
      ident: requestPayload.ident ?? null,
      detailUrl,
      wordList: data.wordList,
      sha256: { 'image.png': meta.images.bg.sha256 },
      summary: `words=${data.wordList.join('')} bg=${size ? `${size.width}x${size.height}` : '?'}`,
    };
  } finally {
    await context.close().catch(() => {});
  }
}
