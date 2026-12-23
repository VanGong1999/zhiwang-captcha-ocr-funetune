# 复现与使用指南

> 所有路径均以本仓库根目录为基准。敏感信息（Cookie、账号、API Key）统一放在本地 `.env` 或 `feishuagent/config/runtime.env`，已被 `.gitignore` 忽略，**不要提交**。

## 1. 环境准备

```bash
# 查看环境变量模板并创建本地 .env（填写真实值，勿提交）
cp .env.example .env
# 在 bash/zsh 中加载 .env（按需）
set -a; source .env; set +a
```

- 采集器 / 标注页面：Node.js 22、Playwright 1.65.2、Chromium。
- 模型训练：Python 3.12 + PyTorch + timm（charWord/clickWord 训练记录在 Apple M4 MPS 上完成）。
- 本地推理（FeishuAgent 集成）：仅需 `numpy`、`Pillow`、`onnxruntime`、`python-dotenv`、`playwright`（完整依赖见 `feishuagent/requirements-captcha.txt`）。

## 2. 采集与标注（collector/）

```bash
cd collector
npm install                      # playwright@1.65.2
# (仅 clickWord 需要登录 Cookie) 从本机 Chrome 导出 Cookie 到本地文件（默认 cnki-cookies.json，已被忽略）
node extract-cookies.mjs
# 也可以写到仓库外并通过环境变量指定
# CNKI_COOKIES_OUT=/path/outside/cnki-cookies.json node extract-cookies.mjs

# 单轮测试（只采 clickword）
node collect.mjs --once --only clickword
# 同时采集其它类型
node collect.mjs --once --only blockpuzzle
node collect.mjs --once --only charword
node collect.mjs --once --only tencent
# 默认输出到 collector/data/，可用 --out 或 CNKI_OUT_DIR 覆盖
node collect.mjs --out /path/to/data --clickword-interval 10
```

标注页面（会调用本机 `codex` CLI 做 GPT 视觉预标注，可用 `--prefetch off` 关闭）：

```bash
cd collector
node annotator/server.mjs \
  --data /path/to/data \
  --annotations /path/to/data/annotations/clickword.jsonl
# 也可用环境变量：CNKI_DATA_DIR、CNKI_ANNOTATIONS_FILE
# 导出 YOLO 格式
node annotator/export-yolo.mjs --data /path/to/data --annotations /path/to/annotations/clickword.jsonl --out /path/to/yolo
```

## 3. 下载已发布数据集并摆放路径

两个数据集托管在 Hugging Face / ModelScope（链接见 `docs/DATASETS.md`）：

```bash
# Hugging Face 方式（示例：charWord）
hf download gong0907/cnki-charword-captcha-dataset --repo-type dataset --local-dir /tmp/charword-ds
# clickWord
hf download gong0907/cnki-clickword-captcha-dataset --repo-type dataset --local-dir /tmp/clickword-ds
```

或 ModelScope：

```python
from modelscope.hub.snapshot_download import snapshot_download
snapshot_download("gongfan990/cnki-charword-captcha-dataset", repo_type="dataset", local_dir="/tmp/charword-ds")
```

将下载的 `data/` 与 `annotations/` 拷到本仓库对应数据集目录（或建立符号链接）：

```bash
# charWord: 需要 data/charword/.../image.jpg 与 annotations/charword.jsonl
ln -s /tmp/charword-ds/data finetune/charword-dataset/data
ln -s /tmp/charword-ds/annotations/charword.jsonl finetune/charword-dataset/annotations/charword.jsonl

# clickWord: 需要 data/clickword/.../image.png 与 annotations/clickword.jsonl；
#            finetune/clickword-dataset/finetune/annotations_corrected.jsonl 已随仓库提供
ln -s /tmp/clickword-ds/data finetune/clickword-dataset/data
ln -s /tmp/clickword-ds/annotations/clickword.jsonl finetune/clickword-dataset/annotations/clickword.jsonl
```

> charWord 的 `common.py` 会自动叠加 `ocr-finetune/relabels.json` 中的 4 条纠错；clickWord 训练使用 `annotations_corrected.jsonl`。

## 4. charWord 微调与导出

```bash
cd finetune/charword-dataset/ocr-finetune
# 依赖：torch, torchvision, timm, numpy, Pillow（请使用你的 Python 环境，例如 python -m venv .venv）
# 划分文件 splits.json 已固定（seed=42），无需重跑 make_splits.py

# 阶段一：筛查（5 折 ResNet18@64×192），收集 OOF 预测
python train.py --name screen_r18_64x192 --arch resnet18.a1_in1k --h 64 --w 192 --fold 0 --epochs 20
# 其余 fold 1..4 同理；然后 OOF 查错
python find_label_errors.py runs/screen_r18_64x192

# 阶段二：干净标签最终 5 折 + 2 个全量模型（脚本内假设使用 .venv/bin/python，按需修改）
bash run_final.sh

# 评估与汇总
python eval_ensemble.py --runs runs/final_r18_80x240 runs/screen_r18_64x192 --tta
python report_metrics.py

# 组装模型 + 导出 ONNX（生成 models/ 与 models/onnx/）
python assemble_models.py
python export_onnx.py --manifest models/manifest.json --out-dir models/onnx

# 推理
python predict.py --models models/*.pt --tta -- /path/to/image.jpg
python predict_onnx.py --models models/onnx/*.onnx --tta -- /path/to/image.jpg
```

PaddleOCR 零样本基线（可选，需要 paddle 环境）：见 `eval_paddle.py`、`paddle_prepare.py` 与 `REPORT.md`。

## 5. clickWord 微调与导出

```bash
cd finetune/clickword-dataset/finetune
# 背景差分 / 字形恢复 / 纠错（数据已随仓库提供关键产物）
python build_corrected.py
# 生成器复刻与合成数据
python synth.py
python gen_synth_crops.py --n-images 15000
python gen_synth_images.py --n-images 24000
# 分类器（487 类）与检测器（CenterNet）
python train_cls3.py --name cls3_r18_64 --epochs 10 --bs 256 --synth-max 60000 --synth-per-epoch 24000
python train_det.py --name det_r18_256 --epochs 8 --bs 32 --synth-max 10000
# 端到端评估
python evaluate_e2e.py --split test --models runs/cls3_r18_64/best.pt --out reports/e2e_test_cls.json
python evaluate_e2e.py --split test --models runs/cls3_r18_64/best.pt \
  --detector runs/det_r18_256/best.pt --out reports/e2e_test_detector.json
# 组装模型与 ONNX 导出（会生成 assets: vocab / bg / template_matrix）
python assemble_models.py
python export_onnx.py
# 推理示例（需准备图片与 meta.json 中的 wordList）
python predict.py --image /path/to/image.png --words 跳,屋,经
```

说明：`clickword-dataset/fonts/WenQuanZhengHei.ttf` 与 `backgrounds/bg*.png` 已包含在仓库中；`synth_crops/`、`synth_images/`、`real_cache/` 与模型权重因体积较大未提交，可按上述脚本重新生成/训练。

## 6. FeishuAgent 本地模型集成

- 核心模块：`feishuagent/rag/cnki_captcha.py`、`feishuagent/rag/cnki_local_models.py`、`feishuagent/scripts/codex_batch.py`。
- 模型已发布到 Hugging Face / ModelScope（链接见 `docs/MODELS.md`），可直接下载：
  - `hf download gong0907/cnki-charword-captcha-ocr --local-dir /path/to/cnki-charword-captcha-ocr`，`CNKI_CHARWORD_MODEL_DIR` 指向其 `onnx/` 目录；
  - `hf download gong0907/cnki-clickword-captcha-ocr --local-dir /path/to/cnki-clickword-captcha-ocr`，`CNKI_CLICKWORD_MODEL_DIR` 指向该仓库根目录（保留 `onnx/` 与 `assets/`）。
- 也可以使用本地 `finetune/` 下导出的模型（或设置环境变量）：
  - `CNKI_CLICKWORD_MODEL_DIR=.../finetune/clickword-dataset/finetune/models`
  - `CNKI_CHARWORD_MODEL_DIR=.../finetune/charword-dataset/ocr-finetune/models/onnx`
- 配置：`feishuagent/config/runtime.env.example` → `feishuagent/config/runtime.env`。
- 调用统一入口 `solve_verification(page)` 即可自动识别并处理 clickWord / blockPuzzle / charWord / 腾讯 TCaptcha；本地模型不可用或置信度不足时回退 Codex 视觉，再失败保持人工处理（详见 `feishuagent/integration_hooks.md`）。
- 精简测试：

```bash
cd feishuagent
pip install -r requirements-captcha.txt
PYTHONPATH=. python -m unittest tests.test_cnki_local_models tests.test_cnki_tencent -v
```

> `tests/test_cnki_captcha.py` 依赖完整 FeishuAgent 的 `rag.cnki` / `rag.paper_catalog`，本仓库只作参考保留；缺少本地数据或模型权重时相应用例会自动跳过。
