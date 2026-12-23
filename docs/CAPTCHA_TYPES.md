# 四种知网验证码：来源、数据格式与求解实现

本仓库围绕 CNKI（知网）实际出现的 4 种验证码展开：**blockPuzzle（拼图滑块）**、**charWord（字符输入）**、**clickWord（点选文字）**、**tencent（腾讯 TCaptcha 滑块）**。本文档说明每种验证码的数据来源接口、落盘格式、求解实现及对应代码位置。

> 所有采集只保存验证码接口返回的原始图片与题目元数据，不破解页面、不提交验证结果、不保存账号密码。Cookie、账号与实际采集数据不随仓库提交。

---

## 0. 总览

| 类型 | 触发入口 | 采集到的核心字段 | 图像 | 求解方式 | 对应代码 |
|---|---|---|---|---|---|
| **blockPuzzle** | `kns.cnki.net/kns8s/defaultresult/index?kw=test` → 302 `/verify/home?captchaType=blockPuzzle...` | `originalImageBase64`（底图）、`jigsawImageBase64`（拼图块） | 底图 `bg.png` + 拼图块 `piece.png` | 页内 JS 对拼图块 alpha 掩码做灰度归一化互相关，求水平缺口偏移后拖动滑块；以 `/verify-api/web/check` 的 `data.result === true` 且离开 `/verify/` 判成功 | `collector/lib/blockpuzzle.mjs`；`feishuagent/rag/cnki_captcha.py::solve_blockpuzzle` |
| **charWord** | 直接访问 `/verify/home?captchaType=charWord&ident=d3624d&captchaId=<随机UUID>&returnUrl=` | `originalImageBase64` | 120×40 JPEG（RGB），4 位数字/字母 | 本地 10 模型 ResNet18 ONNX 集成（4 位置×10 类），联合置信度阈值；失败回退 Codex 视觉转录 | 采集 `collector/lib/charword.mjs`；微调 `finetune/charword-dataset/ocr-finetune/`；推理 `feishuagent/rag/cnki_local_models.py` |
| **clickWord** | 带登录 Cookie 打开 `kns.cnki.net/kcms/detail/detail.aspx?...` 详情页 → 302 `/verify/home?captchaType=clickWord...`（5 个详情页轮换） | `originalImageBase64`、`wordList`（3 个目标汉字） | 310×155 PNG（RGB），3 个目标汉字 + 1 个干扰字，487 字闭集 | 3 张固定底图背景差分（或 CenterNet 检测）→ 487 类 ResNet18 分类 + 487×90° 字体模板得分 → 按 `wordList` 做 4 选 3 全局最优匹配 → 输出 3 个点击点 | 采集 `collector/lib/clickword.mjs`；微调 `finetune/clickword-dataset/finetune/`；推理 `feishuagent/rag/cnki_local_models.py` |
| **tencent** | 打开 `https://login.cnki.net/` → 调用页面 `window.captcha.show()` 弹出腾讯天御/TCaptcha 滑块（不填账号密码） | `cap_union_new_getcapbysig?img_index=0/1` 两张图片 + `cap_union_prehandle` 脚本 | `img0` 为精灵图（PNG），`img1` 为带缺口底图（实际为 JPEG，服务端误标 `image/png`），另存 `prehandle.js` | 读取 `.tencent-captcha-dy__*` DOM 几何 → 取精灵图拼图块轮廓环 → 底图梯度幅值 FFT 互相关定位缺口 → 按比例换算拖动距离并模拟拖动 → `cap_union_new_verify` 返回 `errorCode=0` 且有 `ticket` 判通过 | 采集 `collector/lib/tencent.mjs`；求解 `feishuagent/rag/cnki_captcha.py::solve_tencent` |

统一调度入口：`feishuagent/rag/cnki_captcha.py::solve_verification(page)`，按 URL/页面 DOM 判断类型后分派到 `solve_clickword` / `solve_blockpuzzle` / `solve_charword` / `solve_tencent`。

---

## 1. blockPuzzle（拼图滑块）

### 来源与采集

- 入口：`https://kns.cnki.net/kns8s/defaultresult/index?kw=test`，被 302 重定向到 `/verify/home?captchaType=blockPuzzle...`。
- 采集：Playwright 拦截 `POST /verify-api/get` 的 200 JSON 响应；成功后：
  - `originalImageBase64` → 底图 `bg.png`
  - `jigsawImageBase64` → 拼图块 `piece.png`
  - `meta.json` 保存请求参数、响应非图片字段、图片字节数/SHA-256/宽高
- 代码：`collector/lib/blockpuzzle.mjs`（`BLOCKPUZZLE_ENTRY_URL`、`parseBlockPuzzlePayload()`、`collectBlockPuzzle()`）。
- 落盘目录：`data/blockpuzzle/YYYY-MM-DD/<HHMMSS>_<captchaId前8位>/{bg.png,piece.png,meta.json}`。

### 自动求解（FeishuAgent）

实现：`feishuagent/rag/cnki_captcha.py` 中的 `BLOCKPUZZLE_JS` + `solve_blockpuzzle()`。

1. 页面内取出两张 `data:image/` 图片，按 `naturalWidth` 排序：宽图为底图，另一张为拼图块；宽度需满足 `W > PW`。
2. 在 canvas 中读取拼图块 `alpha > 20` 的像素集合 `mask`，计算其灰度均值 `vmean` 与中心化向量 `vd`。
3. 对底图每个水平偏移 `L ∈ [0, W - PW]`，只用 `mask` 对应像素计算归一化互相关得分（与 `vd` 的相关系数），取最高分 `best` 与次高分 `second`。
4. 要求最高分 ≥ `0.25`；拖动距离 `dx = best_L - pieceRel`（拼图块在底图中的相对 x）。
5. 按住 `.verify-move-block` 居中位置，用 15 步、每步 20ms 的鼠标移动模拟拖动后松开。
6. 以 `/verify-api/web/check` 响应中 `success == true` 且 `data.result == true` 为通过；随后等待离开 `/verify/` 页面。最多 2 次尝试，否则返回 `False` 交人工处理。

### 验证结果

- 周报记录：对 200 张真实采集 blockPuzzle 样本离线复测，匹配得分最低 **0.557**、中位数 **0.898**，端到端自动化用例验证“匹配缺口 → 拖动 → 页面校验 → 自动跳转”全流程通过。
- 相关测试：`feishuagent/tests/test_cnki_captcha.py` 的 `BlockPuzzleTests`，以及 `feishuagent/tests/test_cnki_tencent.py::RealBlockPuzzleTests`（使用 `collector/data/blockpuzzle` 真实样本，缺数据自动跳过）。

---

## 2. charWord（字符验证码）

### 来源与采集

- 入口：直接访问 `https://kns.cnki.net/verify/home?captchaType=charWord&ident=d3624d&captchaId=<随机UUID>&returnUrl=`（`collector/lib/charword.mjs::charWordEntryUrl`）。
- 采集：拦截 `POST /verify-api/get` 响应，取 `originalImageBase64`；按文件魔数确定扩展名（JPEG），落盘 `image.jpg` + `meta.json`。
- 数据规模（已发布数据集）：**5,071 张**，全部为 120×40 JPEG，4 位数字 0–9；采集于 2026-12-19（927 张）与 2026-12-20（4,144 张）。
- 标注：GPT 视觉预标注（5,071 条，模型 `gpt-6.1-terra` / `gpt-6.2-astra` / `gpt-6.3-astra`）+ 人工审核 + 5 折 OOF 反查纠错 4 处。

### 自动求解（微调 + 本地 ONNX 集成）

训练代码：`finetune/charword-dataset/ocr-finetune/`；详细报告：`finetune/charword-dataset/ocr-finetune/REPORT.md`。

- 模型结构：`timm` 预训练 ResNet18/34 + `AdaptiveAvgPool2d((1, 8))` + `Linear(num_features*8, 40)` → reshape `(4, 10)`；无需检测框/CTC，天然输出 4 位。
- 训练：80×240 与 64×192 输入；AdamW + cosine + 3 epoch warmup + EMA 0.998；5 折交叉验证 + 2 个全量模型；数据增强含旋转/平移/缩放/错切、颜色抖动、40% 随机黑色干扰线、30% JPEG 重压缩。
- 部署模型：`models/` 共 12 个模型（5 个 80×240 干净标签 CV + 5 个 64×192 筛查 CV + 2 个全量模型），并导出 12 个 ONNX；`models/onnx/manifest.json` 中 `cv_clean`/`cv_screen` 共 10 个 CV 模型被 FeishuAgent 本地推理使用。
- 推理：`feishuagent/rag/cnki_local_models.py::_CharwordEngine`
  - 将图像 resize 到每模型 `(h, w)`，ImageNet mean/std 归一化；
  - 10 个 ONNX 模型输出 `(4, 10)` logits 求平均概率；
  - 4 个位置取 argmax 得 4 位数字；联合置信度 = 4 个位置最大概率之积；低于 `CHARWORD_MIN_CONF`（默认 0.40）返回 `None`，回退 Codex。
- 回退：`cnki_captcha.py::_recognize_charword_codex` 将图放大 4 倍（480×160），调用本机 `codex` CLI 转录为 `{"text":"..."}`，校验 `^[0-9A-Za-z]{2,12}$`。
- 页面交互：填入 `.verify-input`，点击 `.verify-btn`，监听 `/verify-api/web/check` 的 `data.result === true`，并等待离开 `/verify/`；最多 2 次。

### 实验结果（详见 REPORT.md）

| 方案 | 测试集 761 张整串准确率 | 5 折 OOF 4,310 张 |
|---|---:|---:|
| PaddleOCR 3.8 PP-OCRv6 medium 零样本 | 93.43%（711/761） | — |
| ResNet18 单模型（10 CV 模型无 TTA） | 平均 99.934%，最低 99.737% | — |
| ResNet18 单模型 + TTA（9 种轻几何增强） | 10/10 模型 100% | — |
| ResNet18@80×240 5 折集成 | **100%（761/761）** | **100%（4,310/4,310）** |
| 10 个 CV 模型合并集成（无/有 TTA） | **100%（761/761）** | **100%（4,310/4,310）** |

---

## 3. clickWord（点选文字）

### 来源与采集

- 入口：带登录 Cookie 访问知网详情页（`collector/lib/clickword.mjs::DETAIL_URLS` 中 5 个 `kns.cnki.net/kcms/detail/detail.aspx?...` 轮换），被 302 到 `/verify/home?captchaType=clickWord...`。
- 采集：拦截 `POST /verify-api/get`，取 `originalImageBase64`（PNG）与 `wordList`（3 个目标汉字）；落盘 `image.png` + `meta.json`。
- 原始采集池共 8,169 张（2026-12-19 / 2026-12-20），其中 5,884 张完成审核标注（5,701 `codex+review` + 183 `manual`）。
- 生成器反向确认：
  - 字库：AJ-Captcha `HAN_ZI` 487 字（与 `wordList` 去重结果一致）；
  - 字体：`WenQuanZhengHei.ttf`，字号 25、近似加粗；随机旋转整数 [-45°, 44°]、随机纯色 RGB(1..254)；
  - 布局：4 个横向槽位，锚点 x ∈ `[13,50)/[74,112)/[136,174)/[198,236)`，基线 y ∈ `[25,130)`；随机隐藏槽位 0–2 之一；
  - 背景：3 张固定底图 `bg6.png / bg8.png / bg9.png`（与采集图背景像素匹配比例均值 97.59%）。
- 标注：GPT 视觉预标注 7,980 条（含部分/失败记录）+ 人工审核 + 背景差分/字体模板反查修正 62 条（1.05%，74 个错误框）。

### 自动求解（微调模型）

训练代码：`finetune/clickword-dataset/finetune/`；报告：`finetune/clickword-dataset/finetune/REPORT.md`。

- 分类器：timm ResNet18@64×64，487 类闭集分类头；真实 18,772 个裁剪块 + 合成 60,000 个裁剪块池，10 epoch，bf16 autocast + EMA。
- 检测器：CenterNet 风格类无关 4 字形检测器（ResNet18 + FPN，输入 256×128，stride-4 热图 + 宽高/偏移回归），用于底图不匹配时兜底。
- 模板匹配：487 字 × 90 角度字形模板，与字形 alpha 掩码（28×28）余弦相似度取最大值，作为额外校验分（`cnki_local_models.py` 中权重 1.0 融合到 log-prob）。
- 运行逻辑（`feishuagent/rag/cnki_local_models.py::_ClickwordEngine.recognize`）：
  1. 读取挑战图与 3 个目标 `words`；若字不在 487 字表则返回 `None`。
  2. 与 3 张固定底图比较（通道差 ≤2 的像素比例，阈值 0.85）：
     - 命中底图：背景差分 → 连通域/颜色聚类拆分合并 → 应恰好得到 4 个字形框，并计算每个字形模板得分；
     - 未命中：使用 CenterNet 检测器取 4 个热图峰值框。
  3. 分类器输出 4（或 4 个检测框）字形 × 487 类的概率；取 log 后与模板分相加（仅背景差分模式且权重 1.0）。
  4. 对 `G` 个框的 3 排列（4P3=24）做全局最优匹配，取最高分排列；计算 softmax 后验置信度 `conf` 与最优/次优 margin。
  5. `conf < CLICKWORD_MIN_CONF`（0.60）或 `margin < CLICKWORD_MIN_MARGIN`（0.50）时返回 `None`，回退 Codex。
  6. 返回按 `wordList` 顺序排列的 3 个框中心点（原图 310×155 坐标系）。
- 页面点击：`_click_points` 按图片渲染尺寸缩放点击坐标（`box.x + x*box.width/310`），依次点击 3 个点；监听页面自身校验并等待离开 `/verify/`；最多 2 次。
- 回退：`_recognize_clickword_codex` 将图放大 3 倍（930×465），调用本机 `codex` CLI 视觉返回 `{"points":[{"char","x","y"},...]}`。

### 实验结果（详见 REPORT.md）

| 方案 | 测试集 588 张整图 3/3 | 指标 |
|---|---:|---|
| 背景差分精确框 + 分类器 + `wordList` 匹配 | **100%（588/588）** | 中心误差 0 px，最小置信度 0.9434 |
| CenterNet 检测器 + 分类器 + 匹配 | **100%（588/588）** | 平均中心误差 0.67 px；检测器 sample_all4 IoU≥0.5 99.49% |
| 分类器 + 模板融合 w=2 | **100%（588/588）** | 最小置信度 0.9656 |
| 纯字体模板匹配 | 99.83%（587/588） | 唯一失败：顶部裁切「河」 |
| 仅分类器 64×64 裁剪 | 单字 98.30%（test） | `wordList` 3 选 4 约束后整图 100% |

- 只使用 numpy + Pillow + onnxruntime 即可推理；周报记录 clickWord 单张约 0.05 s、charWord 单张约 0.19 s。

---

## 4. tencent（腾讯 TCaptcha 滑块）

### 来源与采集

- 入口：打开 `https://login.cnki.net/`，等待页面 `window.captcha.show()` 弹出腾讯天御/TCaptcha 滑块（不填账号密码、不提交登录）。
- 采集：监听响应 URL：
  - `cap_union_new_getcapbysig?img_index=0/1` 两张图片（`img0` 精灵图 PNG，`img1` 带缺口底图 JPEG，服务端 Content-Type 误标为 `image/png`，采集器按魔数嗅探扩展名）；
  - `cap_union_prehandle` 脚本（保存 `prehandle.js`）。
- 落盘：`data/tencent/YYYY-MM-DD/<HHMMSS>_<sess前8位>/{img0.png,img1.jpg,prehandle.js,meta.json}`。
- 代码：`collector/lib/tencent.mjs`（`LOGIN_URL`、`indexCaptchaImages`、`assertValidCaptchaImages`、`collectTencent`）。

### 自动求解（FeishuAgent）

实现：`feishuagent/rag/cnki_captcha.py` 中 `is_tencent_captcha`、`_tencent_challenge`、`_tencent_gap_dx`、`_tencent_drag`、`solve_tencent`。

1. **识别弹层**：检查 `.tencent-captcha-dy__verify-bg-img`、`.tencent-captcha-dy__fg-item`、`.tencent-captcha-dy__image-area`、`.tencent-captcha-dy__slider-block` 均可见且尺寸 > 0。
2. **读取 DOM 几何与图片 URL**：从 `getComputedStyle` 的 `backgroundImage/backgroundSize/backgroundPosition` 取底图 URL、精灵图 URL、拼图元素矩形、底图/区域/滑块矩形。
3. **裁剪拼图块**：默认按精灵图固定布局 `(cx,cy,cw,ch)=(140,490,120,120)`；若 CSS 可推导缩放，则按 `background-size` / `background-position` 换算实际裁剪区域。
4. **轮廓环**：取拼图 alpha 形状（alpha>120，不足时 alpha>60），用 MinFilter 7（退化时 5）腐蚀求边缘环 `ring = shape & ~erode(shape)`。
5. **底图梯度**：灰度 → 水平/垂直绝对差分之和，`/50` 截断到 [0,1]。
6. **FFT 互相关**：对梯度图与翻转后的轮廓环模板做 `numpy.fft.rfft2` 互相关；限定在拼图初始 y 行、x 从初始位置到 `W-kw` 的范围内找峰值；score < 0.30 判失败。
7. **坐标换算与拖动**：`dx_css = (tx - init_x) * scale`，在 `.tencent-captcha-dy__slider-block` 中心按下，20 步、每步 15ms 拖动并松开。
8. **验证**：监听 `cap_union_new_verify` 响应 JSON，要求 `str(errorCode) == "0"` 且存在非空 `ticket`；随后等待弹层消失。最多 2 次尝试；失败返回 `False` 交人工。

### 验证结果

- 周报记录：真实登录页弹层连续验证 3 次全部一次通过；测试中由合成精灵图/底图验证缺口定位与拖动距离。
- 相关测试：`feishuagent/tests/test_cnki_tencent.py`（`TencentMatcherTests`、`TencentSolverTests`、`LoginWaitTests`）。

---

## 5. 采集器与原始数据目录

采集器位于 `collector/`，基于 Node.js 22 + Playwright 1.65.2；支持四种类型分别开关、限速与后台运行。

原始数据目录（位于本地数据盘，不随 Git 提交）：

```text
data/
  blockpuzzle/YYYY-MM-DD/<HHMMSS>_<id>/{bg.png, piece.png, meta.json}
  tencent/YYYY-MM-DD/<HHMMSS>_<id>/{img0.<png>, img1.<jpg>, prehandle.js, meta.json}
  clickword/YYYY-MM-DD/<HHMMSS>_<id>/{image.png, meta.json}
  charword/YYYY-MM-DD/<HHMMSS>_<id>/{image.jpg, meta.json}
  index.jsonl     # 每次成功一条记录（类型、时间、目录、sha256、id、clickword 的 wordList 等）
  errors.jsonl    # 失败记录
```

- `meta.json` 保存采集时间、页面 URL、请求参数、响应非图片字段（`secretKey`/`token` 等为单次挑战临时字段）、图片字节数/SHA-256/宽高；**发布数据集时临时 token 类字段已清洗**。
- 采集器限速：`/verify-api/get` 约 10 次/分钟，代码使用 62 秒滑动窗口、最多 10 次、最小间隔 6.1 秒。
- 采集代码：
  - `collector/collect.mjs`（参数、并发循环、PID、限速）
  - `collector/lib/{blockpuzzle,clickword,charword,tencent,util,rate-limit}.mjs`
  - 标注页面：`collector/annotator/`（clickWord 框标注 + charWord 文本标注 + GPT 预标注 + YOLO 导出）
- 注意：`collector/extract-cookies.mjs` 用于在本机从 Chrome 导出已登录知网 Cookie 到本地 `cnki-cookies.json`（已被 `.gitignore` 忽略）；也可以设置 `CNKI_COOKIES_FILE` / `CNKI_COOKIES_OUT` 到仓库外路径。**任何 Cookie 文件都不要提交到 Git。**
