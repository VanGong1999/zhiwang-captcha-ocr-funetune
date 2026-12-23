import fs from 'node:fs';
import path from 'node:path';
import {
  DESKTOP_UA,
  nowStamp,
  shortId,
  sha256,
  imageExt,
  sniffImageExt,
  imageSize,
  ensureDir,
  writeJson,
  makeChallengeDir,
} from './util.mjs';

export const LOGIN_URL = 'https://login.cnki.net/';
export const TENCENT_CAPTCHA_APP_ID = '194536355';

export function indexCaptchaImages(items) {
  return items
    .map((it, order) => {
      let params = {};
      try {
        params = Object.fromEntries(new URL(it.url).searchParams);
      } catch {
        // keep empty params for unparsable URLs
      }
      const idxRaw = params.img_index;
      const idx = idxRaw !== undefined && /^\d+$/.test(idxRaw) ? Number(idxRaw) : null;
      return { ...it, params, order, idx };
    })
    .sort(
      (a, b) =>
        (a.idx ?? Number.MAX_SAFE_INTEGER) - (b.idx ?? Number.MAX_SAFE_INTEGER) || a.order - b.order
    )
    .map((it, i) => {
      const sniffed = it.buffer ? sniffImageExt(it.buffer) : 'bin';
      const ext = sniffed !== 'bin' ? sniffed : imageExt(it.contentType);
      return { ...it, imgIndex: it.idx ?? i, file: `img${i}.${ext}` };
    });
}

export function assertValidCaptchaImages(items, errors = []) {
  if (items.length === 0) {
    const detail = errors.length ? ` (${errors[0].error})` : '';
    throw new Error(`no cap_union_new_getcapbysig image captured${detail}`);
  }
  if (errors.length > 0) {
    const total = items.length + errors.length;
    throw new Error(
      `captcha image capture failed: ${errors.length} of ${total} responses errored (${errors[0].error})`
    );
  }
  for (const it of items) {
    if (it.status !== 200) {
      throw new Error(`captcha image status ${it.status} (${it.url || 'unknown url'})`);
    }
    if (sniffImageExt(it.buffer) === 'bin') {
      throw new Error(
        `captcha response is not an image (status ${it.status}, content-type ${it.contentType || 'unknown'}, ${it.buffer ? it.buffer.length : 0} bytes)`
      );
    }
  }
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export async function collectTencent({ browser, outDir, timeoutMs = 25000 }) {
  const started = new Date();
  const deadline = started.getTime() + timeoutMs;
  const context = await browser.newContext({
    userAgent: DESKTOP_UA,
    locale: 'zh-CN',
    viewport: { width: 1280, height: 800 },
  });
  try {
    const page = await context.newPage();
    const captured = { images: [], prehandle: null, errors: [] };

    page.on('response', (res) => {
      const url = res.url();
      const isCapImage = url.includes('cap_union_new_getcapbysig');
      const isPrehandle = url.includes('cap_union_prehandle');
      if (!isCapImage && !isPrehandle) return;
      (async () => {
        try {
          if (isCapImage) {
            const buffer = await res.body();
            captured.images.push({
              url,
              status: res.status(),
              contentType: res.headers()['content-type'] || '',
              buffer,
            });
          } else if (!captured.prehandle) {
            const body = await res.text();
            captured.prehandle = { url, status: res.status(), body };
          }
        } catch (e) {
          captured.errors.push({ url, error: e.message, kind: isCapImage ? 'image' : 'prehandle' });
        }
      })();
    });

    await page.goto(LOGIN_URL, {
      waitUntil: 'domcontentloaded',
      timeout: Math.max(1, deadline - Date.now()),
    });
    await page.waitForFunction(
      () => window.captcha && typeof window.captcha.show === 'function',
      null,
      { timeout: Math.max(1, deadline - Date.now()) }
    );
    await page.evaluate(() => window.captcha.show());

    while (
      captured.images.length < 2 &&
      captured.errors.length === 0 &&
      Date.now() < deadline
    ) {
      await sleep(Math.min(100, Math.max(1, deadline - Date.now())));
    }
    const settleMs = Math.min(500, Math.max(0, deadline - Date.now()));
    if (settleMs > 0) await sleep(settleMs);
    const imageErrors = captured.errors.filter((e) => e.kind !== 'prehandle');
    assertValidCaptchaImages(captured.images, imageErrors);

    const images = indexCaptchaImages(captured.images);
    const stamp = nowStamp(started);
    const first = images[0];
    const relDir = makeChallengeDir(
      'tencent',
      stamp,
      shortId(first.params.sess || first.params.image || '')
    );
    const dir = path.join(outDir, relDir);
    ensureDir(dir);

    const imageMetas = [];
    for (const img of images) {
      fs.writeFileSync(path.join(dir, img.file), img.buffer);
      const size = imageSize(img.buffer);
      imageMetas.push({
        file: img.file,
        imgIndex: img.imgIndex,
        url: img.url,
        status: img.status,
        contentType: img.contentType,
        params: img.params,
        bytes: img.buffer.length,
        sha256: sha256(img.buffer),
        ...(size || {}),
      });
    }

    let prehandleMeta = null;
    if (captured.prehandle) {
      fs.writeFileSync(path.join(dir, 'prehandle.js'), captured.prehandle.body);
      const buf = Buffer.from(captured.prehandle.body);
      prehandleMeta = {
        file: 'prehandle.js',
        url: captured.prehandle.url,
        status: captured.prehandle.status,
        bytes: buf.length,
        sha256: sha256(buf),
      };
    }

    const files = imageMetas.map((m) => m.file);
    if (prehandleMeta) files.push('prehandle.js');
    files.push('meta.json');

    const meta = {
      type: 'tencent',
      collectedAt: started.toISOString(),
      pageUrl: page.url(),
      captchaAppId: TENCENT_CAPTCHA_APP_ID,
      images: imageMetas,
      prehandle: prehandleMeta,
      ...(captured.errors.length ? { captureErrors: captured.errors } : {}),
    };
    writeJson(path.join(dir, 'meta.json'), meta);

    const shaMap = {};
    for (const m of imageMetas) shaMap[m.file] = m.sha256;
    if (prehandleMeta) shaMap['prehandle.js'] = prehandleMeta.sha256;

    const summary = imageMetas
      .map((m) => `${m.file}=${m.width ? `${m.width}x${m.height}` : '?'}`)
      .join(' ');

    return {
      type: 'tencent',
      collectedAt: meta.collectedAt,
      dir: relDir,
      files,
      sha256: shaMap,
      summary,
    };
  } finally {
    await context.close().catch(() => {});
  }
}
