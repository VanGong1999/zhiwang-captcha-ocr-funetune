# 四位数字验证码 OCR 微调报告

> 数据：`finetune/charword-dataset`（5071 张 120×40 JPEG，4 位数字 0–9，蓝色斜体字 + 黑色干扰线 + 灰度背景）
> 代码与产物：`ocr-finetune/`（部署权重在 `models/`，指标与图表在 `reports/`）

## 1. 结论摘要

| 方案 | 测试集 761 张整串准确率 | 交叉验证 OOF 4310 张准确率 |
|---|---|---|
| PaddleOCR 3.8（PP-OCRv6 medium）零样本 | **93.43%**（字符 95.66%，50 错） | — |
| ResNet18/34 单模型（10 个 CV 模型，无 TTA） | 平均 99.934%，最低 99.737% | — |
| ResNet18 单模型 + TTA（10 个 CV 模型） | **全部 10 个均 100%** | — |
| **最终 5 折 ResNet18@80×240 集成（无 TTA / TTA）** | **100%（761/761）** | **100%（4310/4310）** |
| **10 个 CV 模型合并集成（无 TTA / TTA）** | **100%（761/761）** | **100%（4310/4310）** |
| 12 模型部署集成（含 2 个全量模型，无 TTA） | 100%（其中 2 个模型见过测试集） | — |

- **模型选型：ResNet 完胜 PaddleOCR。** 固定 4 位、10 个数字属于闭集分类问题：timm 预训练 ResNet18/34 + 4 个位置各 10 类的分类头（单线性层输出 4×10），无需检测框、无需 CTC/序列解码，天然保证长度=4；在 MPS 上单模型批量推理约 2 ms/张，而 PaddleOCR CPU 为 246 ms/张。最终构建/部署**只使用 ResNet（PyTorch/timm）**，Paddle 仅作为零样本基线做对比。
- **发现并纠正 4 处标注错误**（占 5071 的 0.08%）：均为复核时漏掉的形近数字（8/9、1/7、7/1、7/1），经 6 倍放大 + 去除黑线的蓝色像素掩码 + 同位置参考字形逐张人工复核确认。纠错前 OOF 为 99.907%，纠错后 100%。
- **TTA 与集成效果显著**：无 TTA 时 10 个单模型在测试集共有 4 个样本预测不一致（最多 2 个模型判错），集成全部修正；加入 9 种几何 TTA 后，**10 个单模型在 761 张测试集上各自都是 100%，且 10 个模型对每张测试图完全一致（0 分歧）**。
- 最终部署：`models/` 共 12 个模型（5 个 80×240 干净标签 CV 模型、5 个 64×192 筛查 CV 模型、2 个全量数据模型 ResNet18 + ResNet34），支持 TTA；同时导出 12 个 ONNX（`models/onnx/`，与 PyTorch 输出最大误差 <1e-6）。

## 2. 数据与划分

- 样本：5071 张，标签均为 4 位数字；日期 2026-12-19（927 张）/ 2026-12-20（4144 张）。
- 划分（`splits.json`，seed=42）：固定测试集 761 张（15%），其余 4310 张做 5 折交叉验证（每折 862 张）。所有报告指标都基于该固定划分；测试集从不参与 CV 模型训练。
- 数据完整性：5071 个唯一 id / 唯一 imageSha256，无重复、无缺失，全部可解码为 120×40 JPEG。
- 标签分布：数字 0–9 各出现 1951–2101 次，均衡；3941 个唯一 4 位串（935 个串重复出现，最多重复 6 次，属随机巧合）。
- 标注来源：Codex 视觉预标注 + 人工复核（`source=codex+review`）。人工复核会漏掉少量受干扰线遮挡的形近数字，本次通过 OOF 预测反查并修正（见 §5.4）。

## 3. 模型选型调研：Paddle 还是 ResNet？

**网上资料要点**
- 固定长度验证码的端到端实践普遍采用 ResNet 多位置分类头：ResNet18 在 4 字符验证码上 94.8%（优于 ViT-Tiny 92.4%、Swin-T 93.1%，A10G 上 890 QPS）；ResNet50 微调 4 分类头达 94.7%。
- PaddleOCR 通用模型零样本在验证码上通常仅 48–55%（波兰期刊 Domena 2026 实测 49.07%；CSDN 银行验证码实测 48.3%）；微调其识别模型（rec）后约 75–80%（MDPI 2026），仍弱于定制 CNN 分类器。PaddleOCR 官方讨论 #7905 也指出：固定位置文本可跳过检测模型，只训识别模型。
- 结论：对“固定 4 位 + 固定 10 类数字”的任务，按位置分类的 ResNet 更简单、更快、更准。

**本数据集实测对比**

| 模型 | 测试集整串准确率 | 字符准确率 | 推理速度 |
|---|---|---|---|
| PaddleOCR 3.8 PP-OCRv6 medium（零样本，CPU） | 93.43%（711/761，50 错） | 95.66% | 0.246 s/张（761 张 187s；首次需下载 77MB 模型约 222s，之后加载 15s） |
| ResNet18 单个 CV 模型（MPS，批量） | 99.74%–100%（10 个模型平均 99.934%） | ≥99.9% | ~2 ms/张 |
| ResNet 5 折集成（TTA） | **100%** | **100%** | 单图/批量见 §6 |

PaddleOCR 典型错误：多检/漏检导致长度不对（`7875→17875`、`0998→''`、`1452→452`）、数字混淆（`6907→5907`、`7232→1232`、`6527→5527`）。这说明检测框 + CTC 解码链路对该场景既多余又引入错误。

## 4. 完整微调方案（已全部执行）

### 4.1 模型结构（`common.py: DigitNet`）
- Backbone：`timm` 预训练 `resnet18.a1_in1k`（主力）/ `resnet34.a1_in1k`（集成多样性）。
- 分类头：`AdaptiveAvgPool2d((1, 8))` → Dropout(0.2) → Linear(`num_features*8`, 40) → reshape(4, 10)。即把特征图横向分成 8 个位置桶，输出 4 个位置 × 10 个数字的 logits。
- 损失：4 个位置分别做 10 类交叉熵（label smoothing=0.1）。

### 4.2 训练配置（`train.py`）
- 输入：80×240（最终 CV 与全量 r18）、64×192（筛查与全量 r34，原图 120×40 放大 1.6×/2×）。
- 优化器：AdamW，backbone lr 5e-4，head lr 5×（2.5e-3），weight decay 0.05；3 epoch warmup + cosine 退火；梯度裁剪 2.0。
- EMA：`ModelEmaV3` decay=0.998（use_warmup），验证/保存/推理均用 EMA 权重。
- Batch 64，20 epoch，Apple M4 MPS 训练；`--fold -1 --with-test` 训练全量模型。
- 每个 fold 保存验证集最优 `best.pt`，以及 `val_probs.pt` / `test_probs.pt` / `log.json`。

### 4.3 数据增强（`common.py: CharwordDataset`）
- 几何：±4° 旋转、平移 (4%, 8%)、缩放 0.92–1.08、错切 ±8°（p=0.8）。
- 颜色：ColorJitter(0.3,0.3,0.3,0.05)（p=0.6）、灰度（p=0.1）、高斯模糊（p=0.2）。
- 任务特化：40% 概率随机画 1–2 条黑色干扰线（`draw_random_lines`）；30% 概率按 40–90 质量随机 JPEG 重压缩。

### 4.4 两阶段流程（低成本纠错 + 最终训练）
1. **筛查阶段**（`runs/screen_r18_64x192`）：ResNet18@64×192、原标签、5 折 ×20 epoch，收集 4310 个 OOF 预测。
   - 原始标签 OOF 准确率 99.907%（4306/4310，4 错），测试集 5 折集成 100%。
   - 4 个错误全部是标注把形近数字标错，逐张复核后写入 `relabels.json`（明细见 §5.4）。
   - 另有 1 个被黑线严重遮挡的测试样本 `025434_50707b04`：原标注 3865，早期小模型判 2865；最终 10 模型（TTA）一致判 3865，与人工标签一致，保留原标签。
2. **最终阶段**（`run_final.sh`）：用清洗后的标签重训
   - 5 折 ResNet18@80×240（`runs/final_r18_80x240`），20 epoch；**每折验证集均 100%**。
   - 全量 5071 张训练 2 个部署模型：ResNet18@80×240（seed=1）、ResNet34@64×192（seed=2）。全量模型含测试集，不用于报告测试精度。

### 4.5 推理增强与集成
- **TTA**（`common.py: TTA_OPS`）：原图 + 8 种轻几何变换（缩放 0.93/1.07、x ±2px、y ±1px、±1.5°）共 9 次前向，概率平均（`predict_probs_tta`）。
- **集成**：概率平均。诚实评估使用 10 个 CV 模型（5 final + 5 screen）；部署再加 2 个全量模型共 12 个（`models/manifest.json`）。
- 辅助脚本：`find_label_errors.py`（OOF 查错 + 复核图）、`eval_ensemble.py`（TTA 评估 + 缓存）、`report_metrics.py`（汇总指标）、`assemble_models.py`、`export_onnx.py`、`predict_onnx.py`。

## 5. 结果

### 5.1 最终 5 折 CV（ResNet18@80×240，干净标签）

| fold | val 准确率（862） | 单模型 test（761）无 TTA | 单模型 test + TTA |
|---|---|---|---|
| 0 | 100% | 99.8686%（1 错：`051325_49e3049a` 1159→1199，置信度 0.265） | **100%** |
| 1 | 100% | 100% | **100%** |
| 2 | 100% | 100% | **100%** |
| 3 | 100% | 100% | **100%** |
| 4 | 100% | 100% | **100%** |
| **5 折集成** | — | **100%（761/761）** | **100%（761/761）** |
| **OOF（4310）** | — | **100%（4310/4310）** | **100%（4310/4310）** |

### 5.2 10 个 CV 模型合并集成（5 final + 5 screen，均未见过测试集）

- 无 TTA：测试集 100%（761/761），OOF 100%（4310/4310）；单模型平均 99.934%，最低 99.737%。
- 有 TTA：测试集 100%（761/761），OOF 100%（4310/4310）；**10 个单模型各自测试集都达到 100%**，且对 761 张测试图的预测完全一致（0 分歧）。
- 样本级模型分歧：无 TTA 时 4 张测试图有模型分歧；有 TTA 后 0 张。

### 5.3 置信度与难例分析

联合置信度 = 4 个位置最大 softmax 概率之积（因 label smoothing=0.1，单项最大概率约 0.92，故联合置信度典型值约 0.69，非 0.99）：

| 配置 | 测试集均值 | 测试集 P5 | 测试集最小 | 测试集 <0.5 占比 |
|---|---|---|---|---|
| final 5 折集成（无 TTA） | 0.6828 | 0.6203 | 0.4302 | 0.13% |
| final 5 折集成（TTA） | 0.6893 | 0.6350 | 0.4454 | 0.13% |
| 10 模型 CV 集成（无 TTA） | 0.6874 | 0.6183 | 0.4271 | 0.53% |
| 10 模型 CV 集成（TTA） | 0.6902 | 0.6305 | 0.4322 | 0.39% |
| 12 模型部署集成（无 TTA，测试集含 2 个全量模型） | 0.6886 | 0.6282 | 0.4661 | — |

难例（所有 CV 模型均未在这些样本上训练）：
- `051325_49e3049a`（标签 1159，黑线遮挡第 3 位）：无 TTA 时 9/10 模型判 1159、final fold0 判 1199；TTA 后 10/10 判 1159，集成分概率 `5: 0.5819 vs 9: 0.1819`。
- `025434_50707b04`（标签 3865，黑线遮挡第 1 位）：无 TTA 时 8/10 判 3865（screen fold0/1 判 2865）；TTA 后 10/10 判 3865，`3: 0.6333 vs 2: 0.1662`（无 TTA 时 0.5923 vs 0.2130）。TTA 明显收窄了错误候选的置信度。

### 5.4 标注纠错（`relabels.json` / `label_corrections.json` / `reports/label_review_sheet.png`）

| 样本 | 原标签 | 修正为 | 依据 |
|---|---|---|---|
| `031457_36ac5777` | 3993 | **3893** | 第 2 位有上下两个闭环（8）；两个独立模型 p=0.87~0.93；蓝色掩码与 8/9 参考字形对比 |
| `111926_518a81d9` | 6677 | **6617** | 第 3 位是窄竖笔画 + 左上小旗（1），不是宽顶横的 7；p=0.885 |
| `013125_7c8f5912` | 0572 | **0512** | 第 3 位同上为 1；p=0.947 |
| `035731_40a8bc98` | 1759 | **7759** | 首位为全宽顶横 + 斜干（7）；p=0.796（该图第 2 位同为 7） |
| `025434_50707b04` | 3865 | **保留 3865** | 遮挡严重；原标注 3865，最终 10 模型 TTA 全票 3865 |

> 注意：`common.load_rows()` 会自动叠加 `relabels.json`，原始 `annotations/charword.jsonl` 未被修改。纠错前原始标签 OOF 为 99.907%，纠错后 100%。

### 5.5 部署模型（全量数据，含测试集）核验

- `r18_80x240_full_s1.pt`、`r34_64x192_full_s2.pt`：全量 5071 张训练 20 epoch，训练集/测试集预测均为 100%（仅作合规模核验，不能当留出精度）。
- 12 模型部署集成（无 TTA）在 761 张测试集上 100%（761/761），最小联合置信度 0.4661。
- 单张/批量预测均已用 `predict.py` 和 `predict_onnx.py` 验证一致（同一图输出字符串与置信度一致）。

## 6. 使用方法

```bash
cd finetune/charword-dataset/ocr-finetune

# 最高准确率（推荐）：12 模型集成 + TTA（PyTorch / MPS）
.venv/bin/python predict.py --models models/*.pt --tta -- /path/to/image.jpg [dir ...]

# 最高准确率（ONNX Runtime，CPU，无需 torch 模型加载）：12 模型集成 + TTA
.venv/bin/python predict_onnx.py --models models/onnx/*.onnx --tta -- /path/to/image.jpg [dir ...]

# 快速单模型（~2ms/张 批量，MPS）：例如用 80x240 的 fold1
.venv/bin/python predict.py --models models/r18_80x240_fold1.pt -- /path/to/image.jpg
```

- 输出格式：`路径 \t 4 位数字 \t 联合置信度`。目录输入会递归匹配 `*.jpg` / `*.png`。
- 12 个模型全量加载需要几秒；批量目录推理吞吐高；如需低延迟单张，建议用 1–2 个 80×240 模型（实测单模型 5 折中 4 折无 TTA 即 100%，TTA 后全部 100%）。
- 12 模型 ONNX CPU 实测：100 张 28.6s ≈ 0.29 s/张（无 TTA）；单模型 ResNet18@80×240 在 MPS 批量约 2 ms/张。
- 模型清单与元数据：`models/manifest.json`；ONNX 清单：`models/onnx/manifest.json`。
- 重新导出 ONNX：`.venv/bin/python export_onnx.py --manifest models/manifest.json --out-dir models/onnx`。

## 7. 文件结构与复现

```
ocr-finetune/
  common.py            # 数据/模型/增强/TTA/推理核心
  train.py             # 训练（支持 --fold、--relabel、--with-test、EMA 等）
  run_final.sh         # 阶段二：5 折 80x240 + 2 个全量模型
  make_splits.py       # 生成 splits.json（已固定，无需重跑）
  splits.json          # 761 test + 5 折 CV 划分
  find_label_errors.py # OOF 查错 + 生成复核图
  eval_ensemble.py     # 集成/TTA 评估（缓存概率）
  report_metrics.py    # 汇总所有指标 -> reports/metrics_summary.json
  assemble_models.py   # 组装 models/ + manifest
  predict.py           # PyTorch 集成推理（--tta）
  predict_onnx.py      # ONNX Runtime 集成推理（--tta）
  export_onnx.py       # 单模型/批量导出 ONNX
  eval_paddle.py       # PaddleOCR 零样本基线（.venv-paddle）
  relabels.json        # 4 条标注纠错（common.load_rows 自动应用）
  label_corrections.json
  models/              # 12 个部署 .pt + manifest.json + onnx/（12 个 .onnx）
  reports/             # 评估 JSON、metrics_summary.json、label_review_sheet.png、paddle_zero_shot.json
  runs/                # screen_r18_64x192、final_r18_80x240、final_full_*（best.pt/log.json/probs）
  logs/                # 训练与评估日志
```

复现命令：

```bash
.venv/bin/python make_splits.py                      # 已生成 splits.json（seed=42）
# 阶段一（筛查，5 折并行 2 个一批，同 run_final.sh 的写法）
.venv/bin/python train.py --name screen_r18_64x192 --arch resnet18.a1_in1k --h 64 --w 192 --fold 0 --epochs 20
.venv/bin/python find_label_errors.py runs/screen_r18_64x192
# 阶段二（干净标签最终 5 折 + 2 个全量模型）
bash run_final.sh
# 评估（--tta 会计算并缓存 *_tta.pt 概率）
.venv/bin/python eval_ensemble.py --runs runs/final_r18_80x240 runs/screen_r18_64x192 --tta
.venv/bin/python report_metrics.py
.venv/bin/python assemble_models.py
# Paddle 基线（仅对比，可删除 .venv-paddle）
.venv-paddle/bin/python eval_paddle.py
```

## 8. 局限与建议

- 100% 是**在这 5071 张固定数据集（761 测试 + 4310 OOF）上的实测**；新的验证码若字体/干扰线/配色分布变化，准确率可能下降。建议上线后按联合置信度设阈值（如 <0.5 转人工），并定期抽检低置信样本。
- 目前模型输出 4 位数字，天然匹配本数据集（全部为 4 位数字）。若出现字母/变长，需要重新设计字符集/头。
- 人工标注仍有约 0.1% 漏检形近数字（8/9、1/7、5/9 等）；本次已修复 4 处。后续扩数据时建议对“模型高置信但标注不一致”的样本做二次复核。
- 全量模型包含测试集，不能用来报告泛化精度；诚实精度以 5 折/OOF 和 10 模型 CV 集成为准（均为 100%）。

## 9. 参考链接（模型选型调研）

- [CSDN：端到端深度学习识别验证码：0.05秒工业级实践](https://blog.csdn.net/weixin_29483277/article/details/162082383)
- [Baidu 开发者：Python OCR 技术在验证码识别中的实践与优化](https://developer.baidu.com/article/detail.html?id=3804363)
- [Domena 2026：验证码识别实验（PaddleOCR 零样本约 49%）](https://pti.org.pl/wp-content/uploads/2026/05/Domena-1-2026_elektroniczna-1.pdf)
- [MDPI Applied Sciences 2026：OCR 模型对比与微调](https://www.mdpi.com/2076-3417/16/23/11976/pdf)
- [BEEI：custom YOLO classifier vs PP-OCRv5 rec](https://beei2.org/index.php/EEI/article/download/11769/5001)
- [IEEE：Chinese Style Matching CAPTCHA](https://ieeexplore.66557.net/stamp/stamp.jsp?tp=&arnumber=11154282)
- [PaddleOCR Discussion #7905：固定位置文本可只训识别模型](https://github.com/PaddlePaddle/PaddleOCR/discussions/7905)
- [CSDN：PaddleOCR 2.1 CRNN 微调英文数字识别](https://nanhubrain.csdn.net/6a3ceadd662f9a54cb84252b.html)
