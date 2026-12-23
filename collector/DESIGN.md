# CNKI 验证码定时收集器 · 设计文档

2026-12-19 · 状态：待批准

## 意图

每 30 秒访问一次 https://www.cnki.net/ 相关的两个验证码入口，把两种验证码的**原始图片**和**题目元数据**存档，供后续分析 / 训练数据集使用。

## 目标

- 每 30 秒一轮，每轮各收集 1 个：
  1. **blockPuzzle（检索安全验证）**：`kns.cnki.net` 检索被重定向到 `/verify/home?captchaType=blockPuzzle...`，页面 `POST /verify-api/get` 返回 `originalImageBase64`（背景图）、`jigsawImageBase64`（拼图块）、`secretKey`、`token`、`ident`、`captchaId` 等。
  2. **tencent（登录滑块验证）**：`login.cnki.net` 打开后调用页面已有的 `window.captcha.show()` 弹出腾讯天御滑块（不填账号密码、不提交登录），抓取 `cap_union_new_getcapbysig?img_index=0/1` 两张 PNG、相关请求 URL 参数及 `cap_union_prehandle` 脚本。
- 原图按原样落盘（PNG/JPEG 字节，不缩放、不截图重编码）。
- 每次落盘附带 `meta.json`（时间、页面 URL、请求参数、captchaId / ident / secretKey / token / sess / image 等非图片字段、文件 sha256、图片宽高）。
- 追加 `index.jsonl` 全局索引，一行一条记录；失败记录写入 `errors.jsonl`。
- 后台常驻，可用 PID 文件停止；提供 `--once` 单轮测试、`--interval` 调整间隔、`--out` 指定输出目录。

## 非目标

- 不破解、不识别、不拖动滑块、不提交任何验证结果或登录表单。
- 不保存账号、密码、Cookie 以外的会话隐私；不采集页面之外的数据。
- 不做去重、清洗、标注（原样收集，后处理留给下游）。

## 约束与容量

- 运行方式：Node.js + Playwright（本机已有 Playwright 1.65.2 与 Chromium 1255 缓存，不新下载浏览器）。
- 频率：默认 30 秒一轮（按轮次开始时间对齐，不叠加并发）；每轮两个站点各 1 次页面访问。
- 体量估算：约 95 KB（blockPuzzle）+ 40 KB（tencent）≈ 140 KB/轮 → 约 400 MB/天。**数据默认写到外置 SSD `collector/data/`**（APFS，剩余约 1.5 TiB）；可用 `--out` 改路径；代码与日志留在 `collector/`。
- 网络：走本机已配置的 Clash（系统代理 127.0.0.1:7897），Chromium 继承系统代理。
- 已实测：headless Chromium 下两种验证码均可正常加载并拿到图片，未触发额外风控。

## 实现方案

考虑过三种：

| 方案 | 做法 | 取舍 |
|---|---|---|
| **A. 统一 Playwright（已选）** | 一个 Node 脚本，每轮用独立 BrowserContext 打开页面，拦截接口响应保存原图 + 元数据 | 两种都拿到原图与完整元数据；单一机制稳定；代价是常驻 Chromium 进程（几百 MB 内存） |
| B. 混合：纯 HTTP + 浏览器 | blockPuzzle 用 HTTP 复放 `/verify-api/get`，tencent 用浏览器 | 轻一点但两套协议、签名/Cookie 变化易碎 |
| C. 只截控件图 | 直接对验证码弹窗截图 | 最简单但画质有损、丢元数据 |

选择 **A**。

## 目录与文件

```
collector/
  package.json          # type: module；依赖 playwright@1.65.2
  collect.mjs           # 入口：参数解析、30s 循环、PID、优雅退出（SIGINT/SIGTERM）
  lib/blockpuzzle.mjs
  lib/tencent.mjs
  lib/util.mjs          # 时间戳、sha256、PNG 宽高读取、jsonl 追加、错误日志
  start.sh / stop.sh    # nohup 启动 / 按 collector.pid 停止
  DESIGN.md / README.md
  docs/superpowers/plans/2026-12-19-cnki-captcha-collector.md
  logs/collector.log
  collector.pid

collector/data/     # 所有采集结果都在 SSD
  blockpuzzle/YYYY-MM-DD/<HHMMSS>_<captchaId前8位>/{bg.png,piece.png,meta.json}
  tencent/YYYY-MM-DD/<HHMMSS>_<会话短id>/{img0.png,img1.png,prehandle.js,meta.json}
  index.jsonl
  errors.jsonl
```

## 每轮流程

1. 顺序执行两个采集器（各自新建、关闭 BrowserContext，保证每次都是全新挑战）：
   - blockPuzzle：监听 `/verify-api/get` 响应 → 访问 `https://kns.cnki.net/kns8s/defaultresult/index?kw=test` 等待 302 到 `/verify/home` 并拿到 JSON → 校验 `code=="0"` 与两张 base64 → 落盘。
   - tencent：打开 `https://login.cnki.net/` → 等 `window.captcha` 就绪 → 监听 `cap_union_new_getcapbysig` 图片与 `cap_union_prehandle` → `captcha.show()` → 等两张图片响应 → 落盘。
2. 任一采集器失败：记录到 `errors.jsonl` 与日志，该类型本轮跳过，不影响另一种与下一轮；单轮内不重试，下一轮重新开始。
3. 按轮次开始时间计算下一轮：若本轮 < 30s 则 sleep 至 30s 到点；若超时则立即开始下一轮并记 warning。
4. 单次采集超时 25s。

## 留给实现者的决定

- 具体文件命名细节、日志格式、PNG 宽高解析实现。
- tencent 若出现非滑块形态（响应 URL/图片数量不同），按实际拦截到的 `cap_union_new_*` 图片和 URL 全量记录到 meta，不视为失败。
- `index.jsonl` 的具体字段命名。
