# 模型发布（Hugging Face / ModelScope）

微调后的模型权重与推理资产已发布在 Hugging Face 与 ModelScope。每个模型仓库均包含完整 PyTorch + ONNX 权重、manifest、配套资产以及中英文详细模型卡（`README.md` / `README.en.md`）。

| 模型 | 用途 | Hugging Face | ModelScope | 关键结果 |
|---|---|---|---|---|
| **CNKI charWord 四位数字验证码 OCR 模型** | 120×40 四位数字验证码整串识别 | https://huggingface.co/gong0907/cnki-charword-captcha-ocr | https://www.modelscope.cn/models/gongfan990/cnki-charword-captcha-ocr | 测试 761 张 **100%**；5 折 OOF 4,310 张 **100%** |
| **CNKI clickWord 点选汉字验证码求解模型** | 310×155 点选汉字：检测 + 487 类分类 + 字体模板 + wordList 约束匹配 | https://huggingface.co/gong0907/cnki-clickword-captcha-ocr | https://www.modelscope.cn/models/gongfan990/cnki-clickword-captcha-ocr | 测试 588 张 **100%（588/588）**；单字分类 98.30%（test） |

---

## 1. charWord OCR 模型

- 仓库文件：
  - `manifest.json`：12 个 PyTorch 模型清单（5 个 `cv_clean` 80×240 + 5 个 `cv_screen` 64×192 + 2 个 `full_data` 全量模型）
  - `*.pt`：12 个 PyTorch checkpoint
  - `onnx/manifest.json` + `onnx/*.onnx`：12 个 ONNX（opset 17），输出已 softmax，与 PyTorch 最大误差 < 1e-6
- 结构：`timm` ResNet18/34 + `AdaptiveAvgPool2d((1,8))` + Dropout(0.2) + 单线性层输出 `4×10`；输入 80×240 或 64×192，ImageNet 归一化。
- 推理：`probs` 形状 `(N, 4, 10)`；每个位置 argmax 得到 4 位数字；联合置信度 = 4 个位置最大概率之积；FeishuAgent 默认阈值 0.40。
- 结果：PaddleOCR 零样本 93.43% → ResNet18@80×240 5 折集成测试 **100%（761/761）**、OOF **100%（4,310/4,310）**；10 个 CV 模型集成（含 TTA）100%。
- 集成：`CNKI_CHARWORD_MODEL_DIR` 指向模型仓库的 `onnx/` 目录。

## 2. clickWord 求解模型

- 仓库文件：
  - `manifest.json`：分类器/检测器摘要 + 487 字 vocab
  - `cls_00_cls3_r18_64.pt` / `det_best.pt`：PyTorch checkpoint
  - `onnx/manifest.json`、`onnx/cls_00_cls3_r18_64.onnx`（`images N,3,64,64 → probs N,487`）、`onnx/det_best.onnx`（`images 1,3,128,256 → hm/wh/off`）
  - `assets/vocab.json`、`bg6.png`、`bg8.png`、`bg9.png`、`template_matrix.npy`（487×90 字形模板，28×28，L2 归一化）
- 推理流程：固定底图背景差分恢复 4 个字形（或 CenterNet 检测兜底）→ 64×64 裁剪 → 487 类 ResNet18 分类 → 字体模板得分融合 → 按 `wordList` 做 4P3 全局最优匹配 → 输出 3 个点击点；默认阈值 conf ≥ 0.60、margin ≥ 0.50。
- 结果：背景差分 + 分类器 + `wordList` 匹配 **100%（588/588）**；CenterNet + 分类器 **100%（588/588）**；单字分类 98.30%（test）；纯模板 99.83%。
- 集成：`CNKI_CLICKWORD_MODEL_DIR` 指向模型仓库根目录（需保留 `onnx/` 与 `assets/` 结构）。

## 3. 模型权重与数据集的关系

- 训练数据：见 [DATASETS.md](DATASETS.md) 中的 Hugging Face / ModelScope 数据集链接。
- 训练/评估/导出代码与报告：见 [EXPERIMENTS.md](EXPERIMENTS.md) 与仓库 `finetune/` 目录。
- 复现与集成命令：见 [REPRODUCE.md](REPRODUCE.md)。
