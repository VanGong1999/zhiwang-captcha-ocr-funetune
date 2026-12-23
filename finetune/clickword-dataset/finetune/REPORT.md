# CNKI clickWord 点选汉字验证码识别模型微调报告

> 数据：`finetune/clickword-dataset`（5884 张已审核标注，310×155 PNG，每张 3 个目标字 + 1 个干扰字）
> 代码与产物：`clickword-dataset/finetune/`（部署权重 `models/`，评估结果 `reports/`，训练记录 `runs/`）

## 1. 结论摘要

| 方案 | 测试集 588 张「3 个点全部落在目标字框内」 | 字符级/框级指标 |
|---|---|---|
| **混合检测（3 张固定底图背景差分精确分割）+ ResNet18 分类器 + wordList 约束匹配** | **100%（588/588）** | 字框 100% 精确；目标字分类 98.30%（wordList 匹配后 100%） |
| **学习检测器（CenterNet ResNet18）+ 同类分类器 + 匹配** | **100%（588/588）** | 检测器：sample_all4 IoU≥0.5 99.49%，中心落入目标框 100%，平均中心误差 0.68px |
| 纯字体模板匹配（WenQuanZhengHei 487×90 模板）+ 匹配 | 99.83%（587/588） | 模板字形 acc 99.83%；唯一失败为顶部被裁切的「河」 |
| 分类器 + 模板得分融合（weight=1 / weight=2） | **100%（588/588）** | 最小置信度 0.9558 / 0.9656 |
| 仅分类器（64×64 裁剪块，487 类） | 词级 98.53%(val)/98.30%(test)；整图 3/3 95.75%(val)/94.90%(test) | 整图端到端（经 wordList 匹配）100% |

- **不需要通用 OCR / VLM**：字表是封闭的 487 字、每张图 `meta.json` 已给出 3 个目标字；检测 + 487 类闭集分类 +
  `wordList` 约束匹配即可达到 100%。模型小、MPS 可训可推理（单张约 0.1s，含模板校验）。
- **反向确认了验证码生成器（AJ-Captcha clickWord）**：487 字字库与 `HAN_ZI` 字符串完全一致；字体为
  `WenQuanZhengHei.ttf`；背景为 3 张固定底图（`bg6/bg8/bg9.png`）；4 字按 4 个横向槽位绘制、随机旋转
  [-45°,44°]、随机纯色、随机隐藏 1 个（索引 0/1/2）。因此可以程序生成几乎同分布的训练数据，并可逐像素恢复
  每张图全部 4 个字形（含干扰字）的精确框。
- **发现并修正 62 条标注错误**（占 5884 的 1.05%）：框点在了干扰字上（34 条）或两个目标字的框顺序/标签互换
  （28 条）。修正依据是背景差分得到 4 个字形 + 字体模板匹配（`precise`）+ 槽位顺序先验；复核图见
  `reports/annotation_fixes_1..4.png`，明细见 `annotation_corrections.json`。

## 2. 数据与标注修正

- 原始标注：5884 条（source: codex+review 5701 / manual 183），每张图 3 个目标框、共 17652 个目标框；
  标注词 `words` 与 `meta.json` 的 `response.data.wordList` 100% 一致。
- 字符集：全部 8169 张采集图（含 2285 张未标注）的 wordList 去重恰好 487 字，与 AJ-Captcha 的 `HAN_ZI`
  字库完全相等；每字在已标注数据中出现 17–70 次（均值 36.2）。
- 背景/字形恢复：每张图与 3 张固定底图之一逐像素比对（97%+ 像素完全相同，其余为字形像素）→ 背景差分 +
  纯色分割可分离 4 个字形（同一字 4 个字形颜色随机且几乎不重复偶有相近颜色，用连通域 + 颜色拟合拆分/合并），
  5884/5884 张均得到恰好 4 个字形框；与原始标注框的几何对应 100% 覆盖。
- 标注错误修正规则：
  1. 若 4 个字形模板 top1 预测的唯一字集合包含全部 3 个 wordList 字 → 按字形预测映射 word→glyph（修正 62 条）；
  2. 否则保留人工审核映射（模板对贴边裁切/低对比度/已-己 等不可靠）。
  修正后隐藏字槽位分布 {0:1932, 1:1974, 2:1978}，符合 AJ-Captcha 源码 `getRandomInt(1, 4)-1 ∈ {0,1,2}`
  的均匀分布（无 hidden=3），3 个目标框的 x 槽位 100% 单调递增。
- 框坐标统一替换为背景差分得到的像素级紧框（宽高均值 27.6×27.8px）。
- 干扰字伪标签：5884 个干扰字中 5866 个模板得分 ≥0.85（5805 个 ≥0.90），仅将 ≥0.90 的干扰字框以伪标签加入
  分类器训练（label smoothing=0.1）。
- 划分（`splits.json`，seed=42）：train 4708 / val 588 / test 588；测试集与验证集从不参与训练，所有整图指标
  均在 588 张测试集上评估。

## 3. 方案选型（结合网上资料与本数据实测）

- 点选验证码开源/学术方案普遍是「检测 + 字符识别/字形匹配」两阶段（YOLO/DBNet 检测 + CNN 分类或
  PaddleOCR/ddddocr/孪生网络匹配）；对固定字库，闭集分类 + 提示字约束显著优于开放 OCR。
- 实测零样本通用 OCR 在本数据上很弱：PP-OCRv6 medium rec 对字形裁剪块仅 71.0% 字符准确率；
  PP-OCRv6 medium det 对整图字形召回仅 43.3%（IoU 0.5）——必须微调/定制。
- 因此采用：
  1. **检测**：CenterNet 风格类无关字形检测器（ResNet18 + FPN，输入 256×128，stride 4 热图 + 宽高/偏移回归）；
     另用「3 张固定底图背景差分」作为主路径（对当前 CNKI 验证码像素级精确，且天然得到字形掩码供模板校验）。
  2. **识别**：487 类闭集分类器（timm ResNet18@64×64，真实 18772 个裁剪块 + 合成 60000 个裁剪块池，每轮
     24000 个，10 epoch，bf16 autocast，EMA），同时保留字体模板匹配得分作为额外校验（仅背景差分模式可用）。
  3. **解码**：对全部字形框 × wordList 3 个字做全局最优匹配（4P3=24 种排列，最大化 sum log P），输出
     3 个点击点（框中心）与置信度/ margin；低于阈值判失败重试。
- 与「使用 YOLO11n / RT-DETR 检测器」的差异：CenterNet 更轻（无 anchor/NMS，直接热图峰值），在本任务上
  1 个 epoch 即达验证集 100% 框召回；换成 YOLO/RT-DETR 预计精度相近，但需要额外依赖且未必更快。

## 4. 模型训练与结果

### 4.1 生成器复刻与合成数据

- 字体：`WenQuanZhengHei.ttf`（AJ-Captcha 仓库自带），25px、近似加粗（4x 渲染 stroke=1 再降采样）；
  与 41 个真实字形掩码匹配，平均 IoU 0.746，第二名 STHeiti 0.616 / NotoSansSC 0.541。
- 合成规则按 AJ-Captcha `ClickWordCaptchaServiceImpl`：4 个不重复字，槽位锚点 x ∈ [13,50)/[74,112)/
  [136,174)/[198,236)，基线 y ∈ [25,130)，角度 ∈ [-45,44]，颜色 RGB(1..254)，随机隐藏 0..2 槽位之一。
- 合成 vs 真实分布校验：框宽高均值 28.07×28.29 vs 27.56×27.76；顶部贴边裁切比例 1.03% vs 1.13%；
  框中心 x 分位数几乎重合。合成数据与真实数据肉眼同分布。
- 产物：`synth_crops/`（15000 张合成图 → 60000 个 64×64 裁剪块）、`synth_images/`（24000 张整图 +
  4 框 + 字标签，供检测器训练）、`sprite_bank.pkl`（487 字 × 90 角度字形精灵）。

### 4.2 分类器（487 类）

- 结构：timm `resnet18.a1_in1k` 预训练 backbone + 487 类全连接头；输入 64×64（目标框外扩 15% 正方形裁剪）。
- 训练：真实 18772 个（含干扰字伪标签）+ 每 epoch 随机 24000 个合成裁剪（60000 池轮换）；10 epoch，
  bs=256，AdamW lr 5e-4 / head 5×，cosine + 3 epoch warmup，label smoothing 0.1，EMA 0.998，
  在线增强（仿射旋转 ±14°/平移/缩放/错切、颜色抖动、灰度、模糊、噪声），MPS bf16 autocast。
- 结果（`runs/cls3_r18_64/log.json`）：
  - val 单字准确率 **98.53%**（1764 个目标字裁剪），3/3 全对 95.75%
  - test 单字准确率 **98.30%**（1764），3/3 全对 94.90%
  - 端到端经 wordList 匹配后 val/test 均 **100%**（见 §5）。单字错误分散（无系统性混淆）；顶部贴边裁切、
    极少样本置信度偏低是最难情形。
- 纯模板匹配对照：单字准确率 val 99.77% / test 99.83%（对干净未裁切字形更强，贴边裁切字形较弱）；
  分类器 + 模板得分融合可互补。

### 4.3 检测器（CenterNet，类无关 4 字形）

- 结构：timm `resnet18.a1_in1k` features(1..4) + FPN（128ch，stride 4 输出 32×64）+ 热图/宽高/偏移头；
  输入 256×128（310×155 等比缩放 0.8258）。
- 训练：真实 train 4708 张（4 个精确框，含干扰字）+ 合成 10000 张；2 epoch（第 2 个 epoch 后已验证集 100%，
  提前停止），bs=32，AdamW lr 5e-4 + cosine，EMA，bf16 autocast，目标为高斯热图 + log(w,h) + 中心偏移。
- 结果（`runs/det_r18_256/log.json`）：
  - val（588）：recall@IoU0.5 **100%**，中心落入目标框 100%，每图恰好 4 框，sample_all4 **100%**，
    平均 IoU 0.9117，平均中心误差 0.68px
  - test（588）：recall@IoU0.5 **99.87%**，中心落入目标框 **100%**，sample_all4 IoU≥0.5 99.49%
    （3 张某框略大/略小但中心仍正确且分类匹配全对），平均 IoU 0.9117，平均中心误差 0.68px

## 5. 端到端评估（588 张测试集）

点击点 = 预测框中心；判定 = 点击点落在修正后的目标字形紧框内（比 AJ-Captcha 服务端 ±25px 容差严格）。

| 配置 | 词级命中 | 整图 3/3 | 平均中心误差 | 最小置信度 | 失败 |
|---|---|---|---|---|---|
| bg-exact 框 + 分类器（val） | 100% | **100% (588/588)** | 0.0px | 0.7671 | 0 |
| bg-exact 框 + 分类器（test） | 100% | **100% (588/588)** | 0.0px | 0.9434 | 0 |
| 学习检测器 + 分类器（test） | 100% | **100% (588/588)** | 0.67px | 0.7104 | 0 |
| 分类器 + 模板融合 w=2（test） | 100% | **100% (588/588)** | 0.0px | 0.9656 | 0 |
| 纯模板（test） | 99.83% | 99.83% (587/588) | — | — | 1（`204406_e1408817` 顶部裁切「河」） |

- 分类器在 588 张测试集所有样本的 3 个点都匹配正确，即使个别单字裁剪分类有误（单字 98.3%），
  wordList 的 3 选 4 约束也把整图准确率拉到了 100%；置信度平均 0.999，仅 1 张检测器模式 <0.9（0.7104，仍正确）。
- 建议上层重试阈值：置信度 < 0.85 或 margin < 0.5 时重试/回退（本测试集无失败样本可触发）。
- 训练集（4708）整图回归评估（仅作一致性检查）：词级/整图 3/3 同样 100%，最小置信度 0.8406。
- 全量 5884 张（train+val+test）在 bg-exact + 分类器路径下整图 3/3 均 100%。

## 6. 使用方法

```bash
cd finetune/clickword-dataset/finetune

# 单张（读取 meta.json 的 wordList）
.venv/bin/python predict.py --image ../data/clickword/2026-12-20/000029_3d8c904a/image.png \
  --meta ../data/clickword/2026-12-20/000029_3d8c904a/meta.json

# 指定 wordList
.venv/bin/python predict.py --image image.png --words 跳,屋,经

# 批量（目录下每个子目录含 image.png + meta.json）
.venv/bin/python predict.py --data-dir ../data/clickword/2026-12-20 --out preds.jsonl --limit 100
```

输出 JSON 示例：

```json
{"ok": true, "mode": "bg", "words": ["跳","屋","经"],
 "clicks": [[86.0,86.5],[180.5,91.0],[221.5,75.5]],
 "boxes": [[72,72,100,101],[166,77,195,105],[209,64,234,87]],
 "chars": ["跳","屋","经"], "confidence": 0.99906, "margin": 7.3158}
```

- 默认加载 `models/cls_00_cls3_r18_64.pt` + `models/det_best.pt`；`--template-weight 1.0` 为默认融合权重
  （权重越大越依赖模板；模板仅在背景匹配时启用）。
- 背景匹配时走 bg-exact（约 0.1s/张，含模板矩阵构建摊薄）；背景不匹配时自动用 CenterNet 检测器（`mode: detector`）。
- `--min-conf` 可设置最低置信度（不足时 `ok: false`）。

### 与 Playwright 点击流程的对接（用户方案核对）

- 本模型在**原图 310×155 坐标系**输出 3 个点（按 `wordList` 顺序）；页面实际显示尺寸若被 CSS 缩放，
  按 `scaleX = 显示宽/310, scaleY = 显示高/155` 换算后，用 `page.mouse.click(elBox.x + x*scaleX, elBox.y + y*scaleY)`
  点击即可；顺序严格按 `wordList`（提示「请依次单击」的顺序）。
- 点击交给页面自己的 JS 做 AES（secretKey）加密与 `/verify-api/.../check` 提交即可，不需要自行拼加密；
  等待离开 `/verify/home` 即成功，1–2 次重试后回退人工是合理策略。注意 AJ-Captcha 服务端校验是「点击点与
  存储锚点每个坐标差 ≤ HAN_ZI_SIZE(25px)」，点击字形框中心有充足余量（本模型中心误差 <1px）。
- 置信度低于阈值（建议 0.85）时不要硬点，直接刷新重试，避免触发风控。

## 7. 文件结构与复现

```
clickword-dataset/finetune/
  annotations_corrected.jsonl   # 5884 条修正后标注（4 字形框 + 目标/干扰字标签）
  annotation_corrections.json   # 62 条修正明细（old/new 框 + 模板预测）
  glyphs6.jsonl / char_scores.npy  # 背景差分恢复的 4 字形 + 模板得分（23536×487）
  splits.json / vocab.json
  backgrounds 上级目录 / fonts/   # 3 张底图 + WenQuanZhengHei.ttf
  synth.py                      # 生成器复刻 + sprite bank 构建
  gen_synth_crops.py            # 合成分类器裁剪块（15000 图 → 60000 块）
  gen_synth_images.py           # 合成检测器整图（24000 张）
  data_cls.py, det_data.py, det_model.py, clickword_infer.py
  train_cls3.py                 # 分类器训练（GPU 批量增强，无 DataLoader worker）
  train_det.py                  # 检测器训练
  evaluate_e2e.py               # 端到端评估（bg / detector / 模板 / 融合）
  predict.py                    # 推理 CLI
  models/                       # cls_00_cls3_r18_64.pt, det_best.pt, manifest.json
  runs/                         # cls3_r18_64/, det_r18_256/（best.pt + log.json + probs）
  reports/                      # e2e_*.json, annotation_fixes_*.png, metrics_summary.json
```

复现命令：

```bash
.venv/bin/python synth.py                                  # 重建 sprite bank（约 70s）
.venv/bin/python gen_synth_crops.py --n-images 15000       # 合成 60000 分类裁剪块
.venv/bin/python gen_synth_images.py --n-images 24000      # 合成 24000 检测整图
.venv/bin/python train_cls3.py --name cls3_r18_64 --epochs 10 --bs 256 --synth-max 60000 --synth-per-epoch 24000
.venv/bin/python train_det.py --name det_r18_256 --epochs 8 --bs 32 --synth-max 10000
.venv/bin/python evaluate_e2e.py --split test --models runs/cls3_r18_64/best.pt --out reports/e2e_test_cls.json
.venv/bin/python evaluate_e2e.py --split test --models runs/cls3_r18_64/best.pt \
  --detector runs/det_r18_256/best.pt --out reports/e2e_test_detector.json
```

## 8. 局限与建议

- **100% 是在本 588 张固定测试集（与 418 张 val）上的实测**；若 CNKI 更换底图/字体/字库或加入新干扰样式，
  bg-exact 路径会失效（自动落到 CenterNet 检测器；若字体/背景变化很大需重新采集少量数据并微调，合成器参数
  也只需改 `synth.py` 的背景/字体配置）。建议上线后按置信度阈值（0.85）监控低置信样本。
- 分类器单字准确率 98.3% 已足够让整图达到 100%，但若想进一步压低单字错误：可训练第二个不同 backbone/seed
  的分类器做概率平均、或把模板得分融进训练目标；当前已提供 bg 模式下的分类器+模板融合（测试集 100%）。
- 测试集随机划分自同一批已标注数据；已标注数据本身经过模板+槽位先验纠错（62 条），并用 hidden 槽位分布
  （0/1/2 均匀、无 3）交叉验证了纠错正确性。
- 2285 张未标注采集图未用于训练；当前模型可直接对它们推理，若需要可自动预标注后人工抽检并入训练。

## 9. 参考链接

- [AJ-Captcha 官方仓库（clickWord 生成器源码、HAN_ZI、WenQuanZhengHei.ttf、pic-click 底图）](https://github.com/anji-plus/captcha)
- [轻量化汉字点选验证码识别方法（计算机科学）](https://www.jsjkx.com/EN/article/openArticlePDF.jsp?id=22832)
- [MgArcher/Text_select_captcha（点选验证码检测+字形匹配）](https://github.com/MgArcher/Text_select_captcha)
- [MianXu/Captcha_Recognizer（YOLO11 + CRNN）](https://huggingface.co/MianXu/Captcha_Recognizer)
- [PaddleOCR 微调 FAQ/文档](https://www.paddleocr.ai/latest/FAQ.html)
