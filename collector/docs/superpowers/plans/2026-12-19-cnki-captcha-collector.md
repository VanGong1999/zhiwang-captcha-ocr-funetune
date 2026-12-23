# CNKI 验证码定时收集器 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 subagent-driven-development（推荐）或 executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 每 30 秒采集一次 CNKI 的检索滑块验证码（blockPuzzle）与登录腾讯滑块验证码（tencent）的原始图片和元数据，全部落盘到 `collector/data/`。

**架构：** 单个 Node.js 进程常驻，每轮顺序用 Playwright 启动两个全新 BrowserContext：一个访问 kns 检索入口、拦截 `/verify-api/get` 的 JSON（内含两张 base64 图片）；一个打开登录页调用 `window.captcha.show()`、拦截腾讯 `cap_union_new_getcapbysig` 两张图片和 `cap_union_prehandle` 脚本。原图与 `meta.json` 按挑战分目录保存，`index.jsonl` / `errors.jsonl` 记录全局流水。

**技术栈：** Node.js 22（ESM）、Playwright 1.65.2（复用本机 Chromium 1255 缓存）、`node:test`。

**规格：** `collector/DESIGN.md`

## 全局约束

- 数据目录默认 `collector/data`（SSD）；代码与日志放 `collector/`。
- 只存档，不破解、不拖动、不提交验证结果、不碰账号密码。
- 默认间隔 30 秒（轮次开始到下一轮开始）；单次采集超时 25 秒。
- 每轮两个采集器各自新建并关闭 BrowserContext；任一失败记 `errors.jsonl`，不中断下一轮。
- 依赖固定 `playwright@1.65.2`（与缓存 Chromium 1255 匹配，不下载浏览器）。

## 审查重点（Review Focus）

- SSD 未挂载 / 不可写 → 启动时立即报错退出，绝不静默写到主盘；运行中写失败记 `errors.jsonl` 并继续。
- 接口超时、返回非 JSON 或 `code!="0"` → 记错误跳过本轮该类型，不留半截目录。
- 腾讯验证码出现非滑块变体（图片数量/顺序不同）→ 仍保存所有捕获图片并按 `img_index` 排序，不崩溃。
- 重复启动 → PID 文件检测存活进程并拒绝第二实例。
- 页面被重定向到非验证页（无预期图片）→ 校验图片数量/PNG 头，抛错记录。

---

### 任务 1：项目骨架与工具模块

**文件：**
- 创建：`package.json`、`.gitignore`、`lib/util.mjs`、`test/util.test.mjs`
- 运行：`git init`、`npm install`

- [ ] **步骤 1：初始化仓库与 package.json**

`git init`，写 `package.json`：

```json
{
  "name": "cnki-captcha-collector",
  "version": "1.0.0",
  "private": true,
  "type": "module",
  "scripts": {
    "test": "node --test test/",
    "collect": "node collect.mjs"
  },
  "dependencies": {
    "playwright": "1.65.2"
  }
}
```

`.gitignore`：`node_modules/`、`logs/`、`collector.pid`、`data/`。安装：`PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1 npm install`。若 npm 拉包失败，改用 `npm install --offline` 或把 `~/.npm/_npx/e41f203b7505f1fb/node_modules/playwright`（及 `playwright-core`）复制进 `node_modules/`。

- [ ] **步骤 2：编写失败的测试 `test/util.test.mjs`**

```js
import test from 'node:test';
import assert from 'node:assert/strict';
import { sha256, pngSize, nowStamp, shortId, imageExt, isPng, makeChallengeDir } from '../lib/util.mjs';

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
```

- [ ] **步骤 3：运行测试确认失败**

运行：`node --test test/`　预期：FAIL（`Cannot find module '../lib/util.mjs'`）。

- [ ] **步骤 4：实现 `lib/util.mjs`**

导出签名（全部具名导出）：

- `DESKTOP_UA`（字符串，桌面 Chrome UA：`Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36`）
- `DEFAULT_OUT = 'collector/data'`
- `nowStamp(date = new Date()) -> {dateDir:'YYYY-MM-DD', timeDir:'HHMMSS'}`（本地时间补零）
- `shortId(input, len = 8) -> string`：去掉非字母数字字符后取前 `len` 位；为空时用 `crypto.randomBytes(4).toString('hex')`
- `sha256(buf) -> string`（hex）
- `pngSize(buf) -> {width, height} | null`：校验 8 字节 PNG 签名后读 IHDR（偏移 16/20 的大端 uint32）
- `isPng(buf) -> boolean`
- `imageExt(contentType) -> 'png' | 'jpg' | 'webp' | 'gif' | 'bin'`
- `ensureDir(dir)`、`writeJson(file, obj)`（2 空格缩进 + 换行）、`appendJsonl(file, obj)`
- `makeChallengeDir(type, stamp, short) -> string`：`${type}/${stamp.dateDir}/${stamp.timeDir}_${short}`（POSIX 相对路径）

- [ ] **步骤 5：运行测试确认通过**

运行：`node --test test/`　预期：7 个测试全部 PASS。

- [ ] **步骤 6：Commit**

```bash
git add package.json package-lock.json .gitignore lib/util.mjs test/util.test.mjs
git commit -m "feat: scaffold collector project and util module"
```

---

### 任务 2：blockPuzzle 采集器

**文件：**
- 创建：`lib/blockpuzzle.mjs`、`test/blockpuzzle.test.mjs`

- [ ] **步骤 1：编写失败的测试 `test/blockpuzzle.test.mjs`**

```js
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
```

- [ ] **步骤 2：运行测试确认失败**

运行：`node --test test/blockpuzzle.test.mjs`　预期：FAIL（模块不存在）。

- [ ] **步骤 3：实现 `lib/blockpuzzle.mjs`**

导出：
- `BLOCKPUZZLE_ENTRY_URL = 'https://kns.cnki.net/kns8s/defaultresult/index?kw=test'`
- `parseBlockPuzzlePayload(json) -> {data, bg, piece}`：`String(json.code) !== '0'` 抛 `verify-api/get returned code=...`；缺任一 base64 字段抛错；`isPng` 不通过抛 `... is not a PNG`；返回剥离两个 base64 字段后的 `data` 与两个 Buffer。
- `async collectBlockPuzzle({ browser, outDir, timeoutMs = 25000 }) -> record`：
  1. `browser.newContext({ userAgent: DESKTOP_UA, locale: 'zh-CN', viewport: { width: 1280, height: 800 } })`，`try/finally` 关闭 context。
  2. 先挂 `page.waitForResponse(r => r.request().method() === 'POST' && r.url().includes('/verify-api/get') && r.status() === 200, { timeout: timeoutMs })`。
  3. `page.goto(BLOCKPUZZLE_ENTRY_URL, { waitUntil: 'domcontentloaded', timeout: timeoutMs }).catch(() => {})`（302 到 `/verify/home` 后页面 JS 自动 POST）。
  4. 等响应；`requestPayload = JSON.parse(resp.request().postData() || '{}')`；`json = await resp.json()`；`parseBlockPuzzlePayload(json)`。
  5. 目录：`path.join(outDir, makeChallengeDir('blockpuzzle', nowStamp(started), shortId(requestPayload.captchaId || data.captchaId || data.token)))`。
  6. 写 `bg.png`、`piece.png`；写 `meta.json`：`{ type:'blockpuzzle', collectedAt: started.toISOString(), pageUrl, request: requestPayload, response: { code, message, success, data }, images: { bg:{file,bytes,sha256,width,height}, piece:{...} } }`。`pageUrl` 用 `page.url()`，若为 `about:blank` 退回请求头 `referer`。
  7. 返回 `record`：`{ type:'blockpuzzle', collectedAt, dir: 相对 outDir 的 POSIX 路径, files:['bg.png','piece.png','meta.json'], captchaId, ident, sha256:{'bg.png':..., 'piece.png':...}, width/height 摘要字符串 summary }`（`summary` 形如 `bg=1024x800 piece=48x155`）。

- [ ] **步骤 4：运行单测 + 实测采集**

运行：`node --test test/`　预期：全部 PASS。
实测（写 /tmp）：

```bash
node --input-type=module -e "
import { chromium } from 'playwright';
import { collectBlockPuzzle } from './lib/blockpuzzle.mjs';
const b = await chromium.launch({ headless: true });
try { console.log(await collectBlockPuzzle({ browser: b, outDir: '/tmp/cnki-test-out' })); }
finally { await b.close(); }
"
```

预期：打印 record，`/tmp/cnki-test-out/blockpuzzle/<日期>/<时分秒>_<id>/` 下有 `bg.png`（约 1024x800）、`piece.png`、`meta.json`，`file` 识别为 PNG。

- [ ] **步骤 5：Commit**

```bash
git add lib/blockpuzzle.mjs test/blockpuzzle.test.mjs
git commit -m "feat: add blockPuzzle captcha collector"
```

---

### 任务 3：tencent 登录滑块采集器

**文件：**
- 创建：`lib/tencent.mjs`、`test/tencent.test.mjs`

- [ ] **步骤 1：编写失败的测试 `test/tencent.test.mjs`**

```js
import test from 'node:test';
import assert from 'node:assert/strict';
import { indexCaptchaImages } from '../lib/tencent.mjs';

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
```

- [ ] **步骤 2：运行测试确认失败**

运行：`node --test test/tencent.test.mjs`　预期：FAIL（模块不存在）。

- [ ] **步骤 3：实现 `lib/tencent.mjs`**

导出：
- `LOGIN_URL = 'https://login.cnki.net/'`、`TENCENT_CAPTCHA_APP_ID = '194536355'`
- `indexCaptchaImages(items) -> [{...,params, imgIndex, file}]`：解析 URL 查询参数；按 `img_index` 数值升序（缺省排后并保持捕获顺序）；按排序后下标 `i` 给 `file = img${i}.${imageExt(contentType)}`。
- `async collectTencent({ browser, outDir, timeoutMs = 25000 }) -> record`：
  1. 新 context（同 UA/locale/viewport），`try/finally` 关闭。
  2. **`page.goto` 之前**挂 `page.on('response', ...)`：命中 `cap_union_new_getcapbysig` 则异步 `await res.body()` push `{url,status,contentType,buffer}` 到 `captured.images`；命中 `cap_union_prehandle` 则 `await res.text()` 存 `captured.prehandle = {url,status,body}`（只存首个）。
  3. `page.goto(LOGIN_URL, { waitUntil: 'domcontentloaded', timeout: timeoutMs })`；`page.waitForFunction(() => window.captcha && typeof window.captcha.show === 'function', null, { timeout: timeoutMs })`；`page.evaluate(() => window.captcha.show())`。
  4. 轮询（每 100ms）直到 `captured.images.length >= 2` 或超时，再等 500ms 收尾。若 0 张抛 `no cap_union_new_getcapbysig image captured`。
  5. `indexCaptchaImages` 排序；目录 `path.join(outDir, makeChallengeDir('tencent', nowStamp(started), shortId(first.params.sess || first.params.image)))`。
  6. 写 `img0.<ext>`、`img1.<ext>`…；有 prehandle 写 `prehandle.js`；写 `meta.json`：`{ type:'tencent', collectedAt, pageUrl, captchaAppId, images:[{file,imgIndex,url,status,contentType,params,bytes,sha256,width,height}], prehandle:{file,url,status,bytes,sha256}|null }`。
  7. 返回 `record`：`{ type:'tencent', collectedAt, dir, files, sha256:{file:hash,...}, summary }`（`summary` 含张数与尺寸，如 `img0=340x160 img1=340x160`）。

- [ ] **步骤 4：运行单测 + 实测采集**

运行：`node --test test/`　预期：全部 PASS。
实测：

```bash
node --input-type=module -e "
import { chromium } from 'playwright';
import { collectTencent } from './lib/tencent.mjs';
const b = await chromium.launch({ headless: true });
try { console.log(await collectTencent({ browser: b, outDir: '/tmp/cnki-test-out' })); }
finally { await b.close(); }
"
```

预期：`/tmp/cnki-test-out/tencent/<日期>/<时分秒>_<id>/` 下有 `img0.png`、`img1.png`、`prehandle.js`、`meta.json`；`img*` 为 PNG 且能读出宽高；`meta.images[*].params` 含 `img_index`/`sess`/`image`。

- [ ] **步骤 5：Commit**

```bash
git add lib/tencent.mjs test/tencent.test.mjs
git commit -m "feat: add tencent login captcha collector"
```

---

### 任务 4：主程序、启停脚本与 README

**文件：**
- 创建：`collect.mjs`、`start.sh`、`stop.sh`、`README.md`

- [ ] **步骤 1：实现 `collect.mjs`**

- 命令行参数（手写解析）：`--interval <秒>`（默认 30）、`--out <目录>`（默认 `DEFAULT_OUT`）、`--timeout <秒>`（默认 25）、`--only <blockpuzzle|tencent>`、`--once`、`--help`；未知参数报错退出 2。
- 启动时 `ensureDir(outDir)`（失败则打印原因并退出 1，绝不回退主盘）；`chromium.launch({ headless: true })`。
- 每轮 `runCycle`：按 `--only` 过滤后的顺序逐个调用采集器：
  - 成功：追加 `outDir/index.jsonl`（record 原样），日志 `${iso} OK ${type} dir=${record.dir} ${record.summary}`，结果 `{type, ok:true}`。
  - 失败：追加 `outDir/errors.jsonl`（`{type, collectedAt: iso, error: err.message}`），日志 `${iso} ERR ${type}: ${msg}`，结果 `{type, ok:false}`；不抛出。
- 循环模式（非 `--once`）：轮次开始到下一轮开始 = `interval` 秒；若本轮超时则立即下一轮并打 WARN；每 200ms 检查 `stopping`。
- 信号：`SIGINT`/`SIGTERM` → 置 `stopping`，当前轮结束后关闭浏览器、删 PID、正常退出。
- PID：非 `--once` 时在脚本目录读写 `collector.pid`；启动时若文件中的 PID 仍存活（`process.kill(pid, 0)` 不抛）则打印 `another collector is running (pid N)` 并退出 1；否则写入 `process.pid`；`exit` 钩子仅当内容等于自身 PID 时删除。
- `--once`：只跑一轮，`finally` 关闭浏览器；任一采集器失败则退出码 1，否则 0。
- 日志写 stdout（由 `start.sh` 重定向到 `logs/collector.log`），每行以 ISO 时间开头。

- [ ] **步骤 2：实现 `start.sh` / `stop.sh`**

`start.sh`（`#!/bin/sh`，`chmod +x`）：`cd "$(dirname "$0")"`；`mkdir -p logs`；若 `collector.pid` 对应进程存活则打印已运行并退出 0；否则 `nohup node collect.mjs "$@" >> logs/collector.log 2>&1 &`，sleep 1 后检查子进程存活：存活打印 `started pid ...`，否则打印日志尾部并退出 1。

`stop.sh`：无 PID 文件打印提示退出 0；`kill -TERM` 后轮询最多 5 秒等退出；成功打印 stopped 并删 stale PID；进程不存在则删 PID 打印 not running。

- [ ] **步骤 3：实现 `README.md`**

简要说明：用途、目录布局、`./start.sh` / `./stop.sh`、`node collect.mjs --once [--only blockpuzzle|tencent]`、`--out`、SSD 要求（未挂载会直接失败）、约 400MB/天、只采集不破解。

- [ ] **步骤 4：端到端验证（写 SSD）**

运行：`node collect.mjs --once --out collector/data`
预期：退出码 0；日志 2 行 OK；SSD 下生成 `blockpuzzle/...`、`tencent/...` 两套目录（各含图片与 `meta.json`）、`index.jsonl` 2 行。人工抽查 `meta.json` 与图片尺寸。

再运行 `./start.sh`，等 35 秒后确认 `logs/collector.log` 有至少 2 轮 OK、`index.jsonl` ≥ 4 行、`collector.pid` 存活；再执行 `./stop.sh` 验证进程退出、PID 清理；最后再次 `./start.sh` 正式常驻。

- [ ] **步骤 5：Commit**

```bash
git add collect.mjs start.sh stop.sh README.md
git commit -m "feat: add 30s collector loop with pid control and launcher scripts"
```
