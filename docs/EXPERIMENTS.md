# 实验报告与数据资产索引

本仓库保留了此前实验的源代码、完整报告、评估指标、划分、纠错明细与训练日志；**不提交模型权重与大规模图片/合成缓存**（体积过大，可按 `docs/REPRODUCE.md` 重新训练或导出）。

## 1. charWord 四位数字验证码 OCR 微调

- 报告全文：`finetune/charword-dataset/ocr-finetune/REPORT.md`
- 代码：`finetune/charword-dataset/ocr-finetune/`（`common.py`、`train.py`、`predict.py`、`predict_onnx.py`、`export_onnx.py`、`eval_ensemble.py`、`report_metrics.py` 等）
- 实验数据与记录：
  - `splits.json`（固定 test 761 + 5 折 CV 4,310，seed=42）
  - `relabels.json` / `label_corrections.json` / `label_review.json`（4 条标注纠错与复核信息）
  - `reports/`（`metrics_summary.json`、`eval_*.json`、`paddle_zero_shot.json`、`label_review_sheet.png`）
  - `runs/**/log.json`（各折/全量模型训练日志；权重 `.pt` 未提交）
  - `models/manifest.json`、`models/onnx/manifest.json`（12 个部署模型与 ONNX 清单；权重未提交）
  - `logs/`（训练 / 评估日志）、`paddle_data/`（Paddle 基线数据列表）
  - `annotations/charword.jsonl`、`annotations/charword-predictions.jsonl`（标注与 GPT 预标注）
- 摘要结果：
  - PaddleOCR 3.8（PP-OCRv6 medium）零样本：测试 761 张整串准确率 93.43%（字符 95.66%）。
  - 单模型（10 个 CV 模型无 TTA）：平均 99.934%，最低 99.737%；单模型 + 9 种 TTA 全部 100%。
  - ResNet18@80×240 5 折集成：测试 **100%（761/761）**、OOF **100%（4,310/4,310）**。
  - 10 个 CV 模型合并集成（无/有 TTA）：测试与 OOF 均 **100%**。
  - 纠错：OOF 反查发现 4 处形近数字误标（3993→3893、6677→6617、0572→0512、1759→7759），纠错后 OOF 100%；纠错前 OOF 99.907%。

## 2. clickWord 点选汉字验证码微调

- 报告全文：`finetune/clickword-dataset/finetune/REPORT.md`
- 代码：`finetune/clickword-dataset/finetune/`（`synth.py`、`extract_glyphs*.py`、`build_corrected.py`、`train_cls3.py`、`train_det.py`、`evaluate_e2e.py`、`predict.py`、`export_onnx.py` 等）
- 实验数据与记录：
  - `annotations_corrected.jsonl`（5,884 条修正后标注：4 字形紧框 + 目标/干扰字）
  - `annotation_corrections.json`（62 条修正明细：old/new 框、模板预测、槽位）
  - `glyphs6.jsonl`（最终版背景差分恢复的 4 字形信息）
  - `splits.json`（train 4,708 / val 588 / test 588，seed=42）、`vocab.json`（487 字）
  - `bg_map.json`（每张图匹配的固定底图与像素匹配比例）
  - `char_scores_vocab.json`（模板匹配字表索引）
  - `reports/`（`metrics_summary.json`、`e2e_*.json`、`annotation_fixes_1..4.png`）
  - `runs/*/log.json`（分类器 / 检测器训练日志；权重未提交）
  - `models/manifest.json`、`models/onnx/manifest.json`（模型与 ONNX 清单；权重未提交）
  - `logs/`、`backgrounds/bg6|bg8|bg9.png`、`fonts/WenQuanZhengHei.ttf`
  - `annotations/clickword.jsonl`、`annotations/clickword-predictions.jsonl`
- 摘要结果：
  - clickWord 端到端 588 张固定测试集：背景差分精确框 + ResNet18 分类器 + `wordList` 匹配 **100%（588/588）**；中心误差 0 px，最小置信度 0.9434。
  - 学习检测器（CenterNet ResNet18）+ 分类器 + 匹配：**100%（588/588）**；检测器 test sample_all4 IoU≥0.5 99.49%，平均中心误差 0.68 px。
  - 单分类器单字准确率 98.30%（test）/ 98.49%（train 口径见报告），`wordList` 约束匹配后整图 100%；纯模板 99.83%（唯一失败为顶部裁切「河」）。
  - 合成数据：按 AJ-Captcha 生成器复刻，累计 60,000 个分类裁剪块、24,000 张检测整图；合成与真实框宽高、裁切比例分布一致。
  - 标注纠错：62 个样本、74 个错误框（1.05%）；修正后隐藏槽位分布 0:1,932 / 1:1,974 / 2:1,978。

## 3. blockPuzzle / 腾讯 TCaptcha 回归验证

- blockPuzzle：页内像素归一化互相关匹配 + 拖动；200 张真实采集样本离线复测匹配得分最低 0.557、中位数 0.898；真实样本端到端测试通过（见 `feishuagent/tests/test_cnki_tencent.py::RealBlockPuzzleTests`）。
- 腾讯 TCaptcha：轮廓环 + 底图梯度 FFT 互相关定位缺口 + 模拟拖动；真实登录页弹层连续 3 次一次通过；合成夹具测试覆盖成功/拒绝/重试路径（`feishuagent/tests/test_cnki_tencent.py`）。
- 详见 `docs/CAPTCHA_TYPES.md` 与 `feishuagent/docs/feishuagent_weekly_report.md`。

## 4. 模型权重与大数据说明

以下内容因体积原因未提交到 Git，已在 `.gitignore` 中忽略：

- 模型权重：`finetune/**/models/*.pt`、`*.onnx`、`runs/**/*.pt` / `*.npy` / `*.onnx`（保留 manifest / log.json）
- 合成与缓存：`synth_crops/`、`synth_images/`、`real_cache/`、`sprite_bank.pkl`、`char_scores.npy`
- 原始数据集图片：`data/`（请从 Hugging Face / ModelScope 下载）
- 运行时缓存与凭据：`node_modules/`、`.venv/`、`__pycache__/`、`.env`、`runtime.env`、`cnki-cookies.json`

模型导出脚本：`finetune/charword-dataset/ocr-finetune/export_onnx.py` 与 `finetune/clickword-dataset/finetune/export_onnx.py`，具体命令见 `docs/REPRODUCE.md`。
