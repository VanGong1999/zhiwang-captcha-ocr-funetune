#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { chromium } from 'playwright';
import { DEFAULT_OUT, ensureDir, appendJsonl } from './lib/util.mjs';
import { collectBlockPuzzle } from './lib/blockpuzzle.mjs';
import { collectTencent } from './lib/tencent.mjs';
import { collectClickWord, DETAIL_URLS } from './lib/clickword.mjs';
import { collectCharWord } from './lib/charword.mjs';
import { SlidingWindowLimiter } from './lib/rate-limit.mjs';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const PID_FILE = path.join(ROOT, 'collector.pid');
const COOKIES_FILE = process.env.CNKI_COOKIES_FILE
  ? path.resolve(process.env.CNKI_COOKIES_FILE)
  : path.join(ROOT, 'cnki-cookies.json');
const CAPTCHA_TYPES = ['blockpuzzle', 'tencent', 'clickword', 'charword'];
// CNKI /verify-api/get allows ~10 requests per rolling 60s (11th returns code=6201).
// Keep a small safety margin on the window and spread requests out to avoid bursts.
const VERIFY_TYPES = new Set(['blockpuzzle', 'clickword', 'charword']);
const VERIFY_RATE_WINDOW_MS = 62_000;
const VERIFY_RATE_MAX = 10;
const VERIFY_RATE_MIN_GAP_MS = 6_100;

const USAGE = `用法: node collect.mjs [选项]
  --interval <秒>           blockpuzzle / tencent 采集间隔，默认 10
  --clickword-interval <秒> clickword（点选文字）采集间隔，默认 10
  --charword-interval <秒>  charword（字符输入）采集间隔，默认 10
  --out <目录>              数据输出目录，默认 ${DEFAULT_OUT}
  --timeout <秒>    单次采集超时，默认 25
  --only <类型>     只采集 blockpuzzle、tencent、clickword 或 charword
  --skip <类型[,类型]> 跳过指定类型（可逗号分隔，例如 --skip blockpuzzle）
  --once            只跑一轮后退出（任一失败退出码 1）
  --help            显示帮助`;

export function parseArgs(argv) {
  const opts = { interval: 10, clickwordInterval: 10, charwordInterval: 10, skip: [], out: DEFAULT_OUT, timeout: 25, only: null, once: false, help: false };
  const failure = (msg) => {
    console.error(msg);
    process.exit(2);
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const need = () => {
      const v = argv[++i];
      if (v === undefined) failure(`missing value for ${a}`);
      return v;
    };
    switch (a) {
      case '--interval': {
        const v = Number(need());
        if (!Number.isFinite(v) || v <= 0) failure('--interval must be a positive number');
        opts.interval = v;
        break;
      }
      case '--clickword-interval': {
        const v = Number(need());
        if (!Number.isFinite(v) || v <= 0) failure('--clickword-interval must be a positive number');
        opts.clickwordInterval = v;
        break;
      }
      case '--charword-interval': {
        const v = Number(need());
        if (!Number.isFinite(v) || v <= 0) failure('--charword-interval must be a positive number');
        opts.charwordInterval = v;
        break;
      }
      case '--out':
        opts.out = path.resolve(need());
        break;
      case '--timeout': {
        const v = Number(need());
        if (!Number.isFinite(v) || v <= 0) failure('--timeout must be a positive number');
        opts.timeout = v;
        break;
      }
      case '--only': {
        const v = need();
        if (!CAPTCHA_TYPES.includes(v)) failure('--only must be blockpuzzle, tencent, clickword or charword');
        opts.only = v;
        break;
      }
      case '--skip': {
        const list = need().split(',').map((s) => s.trim()).filter(Boolean);
        if (!list.length || list.some((t) => !CAPTCHA_TYPES.includes(t))) {
          failure('--skip must be comma-separated blockpuzzle, tencent, clickword, charword');
        }
        opts.skip.push(...list);
        break;
      }
      case '--once':
        opts.once = true;
        break;
      case '--help':
      case '-h':
        opts.help = true;
        break;
      default:
        failure(`unknown argument: ${a}`);
    }
  }
  return opts;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const log = (msg) => console.log(`${new Date().toISOString()} ${msg}`);

function pidAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (e) {
    return e.code === 'EPERM';
  }
}

function acquirePid() {
  if (fs.existsSync(PID_FILE)) {
    const old = parseInt(fs.readFileSync(PID_FILE, 'utf8').trim(), 10);
    if (pidAlive(old) && old !== process.pid) {
      console.error(`another collector is running (pid ${old})`);
      process.exit(1);
    }
  }
  fs.writeFileSync(PID_FILE, `${process.pid}\n`);
}

function releasePid() {
  try {
    const cur = parseInt(fs.readFileSync(PID_FILE, 'utf8').trim(), 10);
    if (cur === process.pid) fs.unlinkSync(PID_FILE);
  } catch {
    // nothing to release
  }
}

export function loadCookieFile(file = COOKIES_FILE) {
  if (!fs.existsSync(file)) {
    throw new Error(`missing ${path.basename(file)} (run: node extract-cookies.mjs)`);
  }
  let cookies;
  try {
    cookies = JSON.parse(fs.readFileSync(file, 'utf8'));
  } catch (err) {
    throw new Error(`invalid ${path.basename(file)}: ${err.message} (run: node extract-cookies.mjs)`);
  }
  if (!Array.isArray(cookies) || cookies.length === 0) {
    throw new Error(`empty ${path.basename(file)} (run: node extract-cookies.mjs)`);
  }
  return cookies;
}

export async function ensureBrowser(browser, launch, logFn = log) {
  if (browser && browser.isConnected()) return browser;
  if (browser) {
    await browser.close().catch(() => {});
    logFn('WARN browser disconnected; relaunching');
    const fresh = await launch();
    logFn('browser relaunched');
    return fresh;
  }
  return await launch();
}

async function runCycle({ collectors, browser, outDir, timeoutMs, indexFile, errorsFile, beforeCollect }) {
  const results = [];
  for (const [type, fn] of collectors) {
    if (beforeCollect) await beforeCollect(type);
    const startedAt = new Date();
    try {
      const record = await fn({ browser, outDir, timeoutMs });
      appendJsonl(indexFile, record);
      log(`OK ${type} dir=${record.dir} ${record.summary || ''}`.trim());
      results.push({ type, ok: true, startedAt: startedAt.getTime() });
    } catch (err) {
      const message = err && err.message ? err.message : String(err);
      const entry = { type, collectedAt: startedAt.toISOString(), error: message };
      try {
        appendJsonl(errorsFile, entry);
      } catch (logErr) {
        log(`ERR cannot write errors.jsonl: ${logErr.message}`);
      }
      log(`ERR ${type}: ${message}`);
      results.push({ type, ok: false, error: message, startedAt: startedAt.getTime() });
    }
  }
  return results;
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    console.log(USAGE);
    return;
  }

  const outDir = opts.out;
  try {
    ensureDir(outDir);
    fs.accessSync(outDir, fs.constants.W_OK);
  } catch (err) {
    console.error(`output directory not writable: ${outDir} (${err.message})`);
    process.exitCode = 1;
    return;
  }
  const indexFile = path.join(outDir, 'index.jsonl');
  const errorsFile = path.join(outDir, 'errors.jsonl');

  const skip = new Set(opts.skip);
  const want = (type) => (!opts.only || opts.only === type) && !skip.has(type);
  const collectors = [];
  if (want('blockpuzzle')) collectors.push(['blockpuzzle', collectBlockPuzzle]);
  if (want('tencent')) collectors.push(['tencent', collectTencent]);
  if (want('clickword')) {
    let detailIndex = 0;
    collectors.push([
      'clickword',
      (args) => {
        const detailUrl = DETAIL_URLS[detailIndex % DETAIL_URLS.length];
        detailIndex++;
        return collectClickWord({ ...args, cookies: loadCookieFile(), detailUrl });
      },
    ]);
    try {
      loadCookieFile();
    } catch (err) {
      console.error(`clickword collector: ${err.message}`);
      process.exitCode = 1;
      return;
    }
  }
  if (want('charword')) collectors.push(['charword', collectCharWord]);
  if (!collectors.length) {
    console.error('no collector types selected (check --only/--skip)');
    process.exitCode = 2;
    return;
  }

  const timeoutMs = Math.round(opts.timeout * 1000);
  const intervalMs = Math.round(opts.interval * 1000);
  const clickwordIntervalMs = Math.round(opts.clickwordInterval * 1000);
  const charwordIntervalMs = Math.round(opts.charwordInterval * 1000);
  const periodFor = (type) => {
    if (type === 'clickword') return clickwordIntervalMs;
    if (type === 'charword') return charwordIntervalMs;
    return intervalMs;
  };
  const nextDue = new Map(collectors.map(([type]) => [type, Date.now()]));

  const verifyLimiter = new SlidingWindowLimiter({
    windowMs: VERIFY_RATE_WINDOW_MS,
    max: VERIFY_RATE_MAX,
    minGapMs: VERIFY_RATE_MIN_GAP_MS,
  });
  const beforeCollect = async (type) => {
    if (!VERIFY_TYPES.has(type)) return;
    for (;;) {
      const now = Date.now();
      if (verifyLimiter.tryAcquire(now)) return;
      const wait = Math.max(20, verifyLimiter.waitMs(now));
      await sleep(Math.min(wait, 500));
    }
  };

  let stopping = false;
  let browser;

  if (!opts.once) {
    acquirePid();
    process.on('exit', releasePid);
    process.on('SIGINT', () => {
      if (!stopping) {
        stopping = true;
        log('received SIGINT, stopping after current cycle');
      }
    });
    process.on('SIGTERM', () => {
      if (!stopping) {
        stopping = true;
        log('received SIGTERM, stopping after current cycle');
      }
    });
  }

  const launch = () => chromium.launch({ headless: true });
  try {
    browser = await ensureBrowser(null, launch, log);
    log(
      `collector started pid=${process.pid} out=${outDir} interval=${opts.interval}s clickword_interval=${opts.clickwordInterval}s charword_interval=${opts.charwordInterval}s timeout=${opts.timeout}s only=${opts.only || 'all'} skip=${opts.skip.join(',') || 'none'} verify_rate=${VERIFY_RATE_MAX}/${VERIFY_RATE_WINDOW_MS / 1000}s gap=${VERIFY_RATE_MIN_GAP_MS / 1000}s once=${opts.once}`
    );
    if (opts.once) {
      const results = await runCycle({ collectors, browser, outDir, timeoutMs, indexFile, errorsFile, beforeCollect });
      process.exitCode = results.every((r) => r.ok) ? 0 : 1;
    } else {
      while (!stopping) {
        browser = await ensureBrowser(browser, launch, log);
        const now = Date.now();
        const due = collectors.filter(([type]) => nextDue.get(type) <= now);
        if (!due.length) {
          const nextAt = Math.min(...collectors.map(([type]) => nextDue.get(type)));
          while (!stopping && Date.now() < nextAt) {
            await sleep(Math.min(200, nextAt - Date.now()));
          }
          continue;
        }
        const startedAt = Date.now();
        const results = await runCycle({ collectors: due, browser, outDir, timeoutMs, indexFile, errorsFile, beforeCollect });
        for (const result of results) {
          nextDue.set(result.type, result.startedAt + periodFor(result.type));
        }
        const elapsed = Date.now() - startedAt;
        const minPeriod = Math.min(...due.map(([type]) => periodFor(type)));
        if (elapsed > minPeriod) {
          log(`WARN cycle took ${elapsed}ms > interval ${minPeriod}ms; starting next immediately`);
        }
      }
    }
  } catch (err) {
    console.error(`fatal: ${err && err.message ? err.message : err}`);
    process.exitCode = 1;
  } finally {
    if (browser) await browser.close().catch(() => {});
  }
  log('collector stopped');
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  await main();
}
