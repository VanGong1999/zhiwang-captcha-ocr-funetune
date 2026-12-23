# 知网验证码 OCR 微调与 FeishuAgent 集成

> **CNKI / 知网四类验证码（blockPuzzle / charWord / clickWord / tencent）的采集、标注、微调、本地推理与 FeishuAgent 集成代码、实验报告和数据资产汇总。**

[![GitHub](https://img.shields.io/badge/GitHub-VanGong1999%2Fzhiwang--captcha--ocr--funetune-181717?logo=github)](https://github.com/VanGong1999/zhiwang-captcha-ocr-funetune)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Playwright](https://img.shields.io/badge/Playwright-1.65%2B-2EAD33?logo=playwright&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-Runtime-005CED)
![Datasets](https://img.shields.io/badge/Datasets-HF%20%2B%20ModelScope-2a78d6)

## 数据集已发布（Hugging Face & ModelScope）

| 数据集 | Hugging Face | ModelScope | 样本 / 图片 |
|---|---|---|---|
| **charWord 四位数字验证码** | [gong0907/cnki-charword-captcha-dataset](https://huggingface.co/datasets/gong0907/cnki-charword-captcha-dataset) | [gongfan990/cnki-charword-captcha-dataset](https://www.modelscope.cn/datasets/gongfan990/cnki-charword-captcha-dataset) | 5,071 张 · 120×40 JPEG · 4 位数字 0–9 |
| **clickWord 点选汉字验证码** | [gong0907/cnki-clickword-captcha-dataset](https://huggingface.co/datasets/gong0907/cnki-clickword-captcha-dataset) | [gongfan990/cnki-clickword-captcha-dataset](https://www.modelscope.cn/datasets/gongfan990/cnki-clickword-captcha-dataset) | 5,884 张 · 310×155 PNG · 3 目标字 + 1 干扰字 · 487 字 |

两个数据集均包含：原始图片、原始审核标注、修正后标注、**GPT 视觉预标注原始记录**（charWord 5,071 条 / clickWord 7,980 条）、固定划分、图像字节嵌入的 Parquet 分片、分布图与中英文详细说明。详细统计与字段见 [docs/DATASETS.md](docs/DATASETS.md)。

## 模型已发布（Hugging Face & ModelScope）

| 模型 | 用途 | Hugging Face | ModelScope | 关键结果 |
|---|---|---|---|---|
| **charWord 四位数字验证码 OCR 模型** | 120×40 四位数字验证码整串识别 | [gong0907/cnki-charword-captcha-ocr](https://huggingface.co/gong0907/cnki-charword-captcha-ocr) | [gongfan990/cnki-charword-captcha-ocr](https://www.modelscope.cn/models/gongfan990/cnki-charword-captcha-ocr) | 测试 761 张 **100%**；5 折 OOF 4,310 张 **100%** |
| **clickWord 点选汉字验证码求解模型** | 310×155 点选汉字：检测 + 487 类分类 + 模板 + wordList 约束匹配 | [gong0907/cnki-clickword-captcha-ocr](https://huggingface.co/gong0907/cnki-clickword-captcha-ocr) | [gongfan990/cnki-clickword-captcha-ocr](https://www.modelscope.cn/models/gongfan990/cnki-clickword-captcha-ocr) | 测试 588 张 **100%（588/588）**；单字分类 98.30%（test） |

- **charWord 模型**：12 个 ResNet18/34 模型（5 个 `cv_clean` 80×240 + 5 个 `cv_screen` 64×192 + 2 个 `full_data` 全量模型），同时提供 PyTorch `.pt` 与 ONNX `.onnx`（opset 17，输出 `(N,4,10)` softmax），`onnx/` 目录可直接用于 FeishuAgent 本地推理。
- **clickWord 模型**：487 类 ResNet18@64×64 分类器 + CenterNet 字形检测器 + 3 张固定底图 + 487×90° 字体模板矩阵（`assets/template_matrix.npy`），PyTorch + ONNX 双格式，包含完整的 `assets/vocab.json`、`bg6/bg8/bg9.png`。
- 详细模型文件说明、输入输出、推理示例与模型卡链接见 [docs/MODELS.md](docs/MODELS.md)。

---

## 1. 项目概览

本项目打通了从验证码采集到智能体自动求解的完整闭环：

```mermaid
flowchart LR
    A["CNKI 四类验证码<br/>blockPuzzle / charWord / clickWord / tencent"] -->|Playwright 采集原图 + 元数据| B["collector/<br/>采集器 + 标注页面"]
    B -->|charWord / clickWord| C["标注（GPT 视觉预标注 + 人工审核）<br/>+ 固定划分"]
    C -->|微调训练 + ONNX 导出| D["charWord 10 模型集成<br/>clickWord 检测 + 487 类分类 + 模板"]
    B -->|blockPuzzle / tencent| E["算法求解<br/>像素互相关 / 梯度 FFT 互相关"]
    D --> F["FeishuAgent<br/>rag/cnki_local_models.py"]
    E --> G["solve_verification(page)<br/>rag/cnki_captcha.py"]
    F --> G
    G -->|页面自身校验通过| H["自动完成验证"]
    G -->|本地模型不可用/低置信| I["Codex 视觉兜底 → 人工兜底"]
```

### 仓库结构

```text
zhiwang-captcha-ocr-funetune/
├── README.md
├── .env.example                 # 环境变量模板（账号 / Cookie / API Key 均留空，不入库）
├── .gitignore                   # 忽略 .env、runtime.env、Cookie、模型权重、原始数据等
├── docs/
│   ├── CAPTCHA_TYPES.md         # ★ 四类验证码的来源接口、数据格式与求解实现
│   ├── DATASETS.md              # ★ HF / ModelScope 数据集链接、统计、字段与读取示例
│   ├── MODELS.md                # ★ HF / ModelScope 模型链接、文件说明与集成用法
│   ├── EXPERIMENTS.md           # 实验报告、指标、日志与数据资产索引
│   ├── REPRODUCE.md             # 环境准备、采集、标注、训练、导出、集成与测试命令
│   └── SECURITY.md              # 隐私与安全说明
├── collector/                   # 验证码采集器 + 标注页面（Node.js / Playwright）
│   ├── collect.mjs
│   ├── lib/{blockpuzzle,clickword,charword,tencent,util,rate-limit}.mjs
│   ├── annotator/               # clickWord 框标注 / charWord 文本标注 / GPT 预标注 / YOLO 导出
│   ├── extract-cookies.mjs      # 本地导出 CNKI Cookie 的工具（输出文件不入库）
│   ├── test/                    # 采集器单测
│   ├── README.md / DESIGN.md / package.json
├── finetune/
│   ├── charword-dataset/
│   │   ├── annotations/         # 原始审核标注 + GPT 预标注
│   │   └── ocr-finetune/        # 代码、REPORT.md、reports/、splits/、日志、manifest、run log.json
│   └── clickword-dataset/
│       ├── annotations/         # 原始审核标注 + GPT 预标注
│       ├── backgrounds/         # 3 张固定背景底图
│       ├── fonts/               # WenQuanZhengHei.ttf
│       └── finetune/            # 代码、REPORT.md、reports/、修正后标注、字形数据、日志、manifest
└── feishuagent/                 # ★ 从 FeishuAgent 抽离的验证码相关代码（非完整项目）
    ├── rag/cnki_captcha.py      # 四类验证码自动求解与页面交互
    ├── rag/cnki_local_models.py # clickWord / charWord 本地 ONNX 推理
    ├── scripts/codex_batch.py   # Codex CLI 视觉兜底
    ├── tests/                   # 验证码相关测试
    ├── config/runtime.env.example
    ├── docs/feishuagent_weekly_report.md
    ├── integration_hooks.md     # 原 FeishuAgent 中 solve_verification 的接入点摘录
    └── requirements-captcha.txt
```

---

## 2. 四类验证码：来源与实现

| 类型 | 来源 / 触发接口 | 图像与题目 | 求解实现（代码位置） |
|---|---|---|---|
| **blockPuzzle** 拼图滑块 | `kns.cnki.net/kns8s/defaultresult/index?kw=test` → `/verify/home?captchaType=blockPuzzle`；拦截 `POST /verify-api/get` 的 `originalImageBase64` + `jigsawImageBase64` | `bg.png` 底图 + `piece.png` 拼图块 | 页内 canvas 读取拼图块 alpha 掩码，对底图做灰度归一化互相关求缺口偏移 `dx`，模拟拖动 `.verify-move-block`；以 `/verify-api/web/check` `data.result=true` 判成功（`collector/lib/blockpuzzle.mjs`、`feishuagent/rag/cnki_captcha.py::solve_blockpuzzle`） |
| **charWord** 字符验证 | 访问 `/verify/home?captchaType=charWord&ident=d3624d&captchaId=<UUID>`；拦截 `POST /verify-api/get` 的 `originalImageBase64` | 120×40 JPEG，4 位数字/字母 | 10 个 ResNet18 CV 模型 ONNX 集成（4 位置×10 类，概率平均），联合置信度阈值 0.40；失败回退 Codex 视觉（4× 放大转录）；填入 `.verify-input` 提交（`feishuagent/rag/cnki_local_models.py`、`cnki_captcha.py::solve_charword`） |
| **clickWord** 点选文字 | 带登录 Cookie 打开 `kns.cnki.net/kcms/detail/detail.aspx?...` 详情页 → `/verify/home?captchaType=clickWord`；拦截 `POST /verify-api/get` 的 `originalImageBase64` + `wordList` | 310×155 PNG，3 个目标汉字 + 1 个干扰字，487 字闭集 | 3 张固定底图背景差分（或 CenterNet 检测）→ 487 类 ResNet18 分类 + 487×90° 字体模板得分 → 按 `wordList` 做全局最优匹配（4P3），按顺序点击 3 个字中心；失败回退 Codex 视觉（`feishuagent/rag/cnki_local_models.py`、`cnki_captcha.py::solve_clickword`） |
| **tencent** 腾讯 TCaptcha | `login.cnki.net` → `window.captcha.show()` 弹出滑块；拦截 `cap_union_new_getcapbysig?img_index=0/1` 两张图片 + `cap_union_prehandle` | `img0.png` 精灵图 + `img1.jpg` 带缺口底图 + `prehandle.js` | 读取 `.tencent-captcha-dy__*` DOM 几何 → 拼图块轮廓环 → 底图梯度 FFT 互相关定位缺口 → 按比例拖动滑块 → `cap_union_new_verify` 返回 `errorCode=0` 且 `ticket` 非空判通过（`collector/lib/tencent.mjs`、`feishuagent/rag/cnki_captcha.py::solve_tencent`） |

更多细节（字段、阈值、算法步骤、失败重试与验证判据）见 **[docs/CAPTCHA_TYPES.md](docs/CAPTCHA_TYPES.md)**。

---

## 3. 主要实验结果

| 任务 | 数据 | 方法 | 结果 |
|---|---|---|---|
| charWord 四位数字 OCR | 5,071 张；test 761 / 5 折 OOF 4,310 | PaddleOCR 3.8 零样本 | 93.43%（711/761） |
| charWord 四位数字 OCR | 同上 | ResNet18@80×240 5 折集成 | **100%（761/761）**；OOF **100%（4,310/4,310）** |
| clickWord 点选文字 | 5,884 张；train 4,708 / val 588 / test 588 | 背景差分精确框 + 487 类 ResNet18 + `wordList` 约束匹配 | **100%（588/588）**；中心误差 0 px |
| clickWord 点选文字 | 同上 | CenterNet 检测器 + 分类器 + 匹配 | **100%（588/588）**；单字分类 98.30%（test） |
| blockPuzzle 拼图滑块 | 200 张真实采集样本 | 像素归一化互相关 + 拖动 | 匹配得分最低 0.557 / 中位数 0.898；真实样本端到端通过 |
| tencent TCaptcha | 真实登录页弹层 | 轮廓环 + 梯度 FFT 互相关 + 拖动 | 真实弹层连续 3 次一次通过 |

完整报告、指标、纠错明细与日志索引见 **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)**，报告原文：

- charWord：`finetune/charword-dataset/ocr-finetune/REPORT.md`
- clickWord：`finetune/clickword-dataset/finetune/REPORT.md`
- FeishuAgent 集成周报：`feishuagent/docs/feishuagent_weekly_report.md`

---

## 4. 关键设计要点

- **charWord**：固定 4 位、10 类数字是闭集分类问题，采用「ResNet 多位置分类头」而非通用 OCR 检测+CTC；支持 9 种轻量 TTA、5 折 CV 集成与 12 模型部署集成；OOF 反查修正 4 处形近数字误标（纠错后 OOF 100%）。
- **clickWord**：反向复刻 AJ-Captcha 生成器（487 字 `HAN_ZI`、`WenQuanZhengHei.ttf`、3 张固定底图、4 槽位/旋转/纯色/随机隐藏），用背景差分恢复全部 4 个字形（含干扰字）像素紧框；发现并修正 62 条标注错误（74 个框）；同分布合成数据 60,000 裁剪块 + 24,000 整图。推理时全部用 numpy + Pillow + onnxruntime，不依赖 torch。
- **blockPuzzle / tencent**：无需训练，直接基于图像匹配与页面 DOM 交互；失败最多重试 2 次，不通过则返回 `False` 交人工处理。
- **FeishuAgent 集成**：`solve_verification(page)` 统一分派，本地模型优先、Codex 视觉兜底、人工最终保障；接入登录等待、首页体检、检索/详情页、目录页人工等待前等环节（摘录见 `feishuagent/integration_hooks.md`）。

---

## 5. 快速开始

```bash
# 1) 环境变量（不要提交 .env）
cp .env.example .env
# 2) 采集器
cd collector && npm install
node extract-cookies.mjs        # 仅 clickWord 需要；输出 cnki-cookies.json（已忽略）
node collect.mjs --once --only charword
node annotator/server.mjs       # 标注页面 + GPT 视觉预标注
```

训练、导出 ONNX、下载数据集到本地、运行 FeishuAgent 集成测试的完整步骤见 **[docs/REPRODUCE.md](docs/REPRODUCE.md)**。

数据集加载示例：

```python
from datasets import load_dataset

cw = load_dataset("gong0907/cnki-charword-captcha-dataset")
kw = load_dataset("gong0907/cnki-clickword-captcha-dataset")
print(cw)  # train 3448 / validation 862 / test 761
print(kw)  # train 4708 / validation 588 / test 588
```

---

## 6. 隐私与安全

- **不提交**：DeepSeek / OpenAI 等 API Key、Hugging Face / ModelScope Token、CNKI 账号密码、Cookie 文件、浏览器 storage-state、`config/runtime.env`、`.env`。
- 以上凭据统一在本地 `.env` / `feishuagent/config/runtime.env` 填写，模板见 `.env.example` 与 `feishuagent/config/runtime.env.example`，`.gitignore` 已覆盖。
- 已验证提交内容不含任何真实密钥或 Cookie；详见 [docs/SECURITY.md](docs/SECURITY.md)。
- 模型权重、原始图片、合成缓存等大文件未提交；通过脚本重新生成或从 Hugging Face / ModelScope 下载。

## 7. 使用声明

- 验证码原图来自 CNKI（知网）验证码接口，著作权归相关权利人所有；本仓库不主张对原图拥有新版权。
- 仅供**学习、研究与教学**使用，**不得用于商业用途、绕过访问控制、批量注册、爬虫滥用或任何违法活动**。
- 数据与代码按“现状”提供，不附带任何明示或默示担保；使用者应自行遵守适用法律与目标网站服务条款。

- GitHub：https://github.com/VanGong1999/zhiwang-captcha-ocr-funetune
- 数据集：Hugging Face `gong0907` · ModelScope `gongfan990`
- 作者 GitHub：https://github.com/VanGong1999
