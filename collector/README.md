# CNKI 验证码定时收集器


> **本副本说明（GitHub 版）**：默认输出目录改为本目录下 `data/`（可用 `--out` 或 `CNKI_OUT_DIR` 覆盖）；登录 Cookie 文件默认为 `cnki-cookies.json`，可用 `CNKI_COOKIES_FILE` 指向外部文件。Cookie、账号、API Key 等敏感信息不要提交到仓库，统一放在本地 `.env`（参考仓库根目录 `.env.example`）。

采集 CNKI 的四种验证码原始图片与题目元数据（当前 `charword` 已采够 5000+ 张暂停采集，`./start.sh` 默认只采 `clickword`，按 10 次/62 秒限速约 9.7 张/分钟；`blockpuzzle`、`tencent`、`charword` 可用 `--skip`/`--only` 调整），**只存档，不破解、不提交**：

- `blockpuzzle`：访问 `kns.cnki.net/kns8s/defaultresult/index?kw=test`，被 302 到 `/verify/home` 安全验证页后，拦截 `POST /verify-api/get` 返回的 `originalImageBase64` + `jigsawImageBase64`（滑块拼图）。
- `tencent`：打开 `login.cnki.net` 后调用页面自带的 `window.captcha.show()` 弹出腾讯天御滑块（不填账号密码），拦截 `cap_union_new_getcapbysig` 的两张图片与 `cap_union_prehandle` 脚本。
- `clickword`：带登录 Cookie 打开 CNKI 详情页（`/kcms/detail/detail.aspx?...`），被 302 到 `/verify/home?captchaType=clickWord` 后，拦截 `POST /verify-api/get` 返回的 `originalImageBase64` + `wordList`（点选文字，提示「请依次单击【…】」）。每轮在 `lib/clickword.mjs` 的 `DETAIL_URLS` 5 个详情页之间轮换。
- `charword`：直接访问 `/verify/home?captchaType=charWord&ident=d3624d&captchaId=<随机UUID>&returnUrl=`，拦截 `POST /verify-api/get` 返回的 `originalImageBase64`（120×40 JPEG，4 位数字/字母加干扰线），用于后续微调字符 OCR 模型。

## 依赖

- Node.js 22、Playwright 1.65.2（`npm install`；本机 Chromium 1255 缓存在 `~/Library/Caches/ms-playwright`，不会重新下载浏览器）。
- 输出默认写到本目录下 `data/`（可用 `--out` / `CNKI_OUT_DIR` 覆盖）。**SSD 未挂载时启动会直接报错退出，不会写到主盘。**
- `clickword` 需要登录 Cookie：在 Chrome 里登录知网后运行

  ```bash
  node extract-cookies.mjs
  ```

  它从本机 Chrome profile 读取 `.cnki.net` Cookie（经 Keychain `Chrome Safe Storage` 解密），写入 `cnki-cookies.json`（权限 600，已被 `.gitignore` 排除，不要提交）。登录过期时采集会报 `not logged in: CNKI login cookies missing or expired`，在 Chrome 重新登录后重跑该脚本即可（采集器每轮重读该文件，无需重启）。首次采集前缺少该文件会直接报错退出。

## 用法

```bash
./start.sh              # 后台启动（默认 --skip blockpuzzle,tencent,charword --clickword-interval 6，只采 clickword），日志 logs/collector.log，PID 写 collector.pid
./stop.sh               # 发送 SIGTERM，等当前轮结束后退出并清理 PID
node collect.mjs --once                               # 立即跑一轮（测试用）
node collect.mjs --once --only clickword              # 只跑一种
node collect.mjs --out /path/to/data --clickword-interval 10 --charword-interval 10 --interval 10   # 自定义输出目录/间隔
```

`--only` 可选 `blockpuzzle`、`tencent`、`clickword`、`charword`；`--skip` 可跳过指定类型（逗号分隔，例如 `--skip blockpuzzle`）；`--interval` 控制 blockpuzzle/tencent（默认 10 秒），`--clickword-interval`、`--charword-interval` 分别控制 clickword、charword（默认均 10 秒）；`--timeout <秒>` 默认 25；`--help` 查看全部选项。重复启动会被 PID 文件拦住。CNKI `/verify-api/get` 约 10 次/分钟限流，采集器对 `blockpuzzle`/`clickword`/`charword` 统一做了滑动窗口 + 6.1 秒最小间隔节流（10 次/62 秒，避免 `code=6201`）。

## 输出结构

```
<out>/
  blockpuzzle/YYYY-MM-DD/<HHMMSS>_<captchaId前8位>/
    bg.png  piece.png  meta.json
  tencent/YYYY-MM-DD/<HHMMSS>_<sess前8位>/
    img0.<png|jpg>  img1.<png|jpg>  prehandle.js  meta.json
  clickword/YYYY-MM-DD/<HHMMSS>_<captchaId前8位>/
    image.png  meta.json
  charword/YYYY-MM-DD/<HHMMSS>_<captchaId前8位>/
    image.jpg  meta.json
  index.jsonl      # 每次成功一条 record（类型、时间、相对目录、文件、sha256、id；clickword 还带 detailUrl/wordList）
  errors.jsonl     # 每次失败一条（类型、时间、错误信息）
```

- 腾讯 `img_index=0` 是滑块/拼图精灵（PNG），`img_index=1` 是带缺口的底图（实际为 JPEG，服务端 Content-Type 误标成 png，故按文件魔数定扩展名）。
- clickword 的 `meta.json` 记录 `detailUrl`、`request`（captchaId/ident）、`response.data.wordList`（3 个待点选汉字）、`secretKey`、`token` 与图片尺寸/sha256。
- 体积：`clickword` 约 55–70 KB/张，每 10 秒一张约 0.5 GB/天；`charword` 约 2.7 KB/张，每 10 秒一张约 25 MB/天；`blockpuzzle`+`tencent` 各每 10 秒一张约 1.8 GB/天；合计约 2.3 GB/天。
- 任一类型失败只记 `errors.jsonl`，不影响其他类型和下一轮；各类型按各自的开始时间对齐间隔。
