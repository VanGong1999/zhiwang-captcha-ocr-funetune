# 数据集发布（Hugging Face / ModelScope）

两个微调数据集已公开发布在 Hugging Face 与 ModelScope，均包含：原始图片、原始审核标注、修正后标注、**GPT 视觉预标注原始记录**、固定划分、Parquet 分片（图像字节嵌入）、分布图与中英文详细数据卡。

| 数据集 | Hugging Face | ModelScope |
|---|---|---|
| **CNKI charWord 四位数字验证码数据集** | https://huggingface.co/datasets/gong0907/cnki-charword-captcha-dataset | https://www.modelscope.cn/datasets/gongfan990/cnki-charword-captcha-dataset |
| **CNKI clickWord 点选汉字验证码数据集** | https://huggingface.co/datasets/gong0907/cnki-clickword-captcha-dataset | https://www.modelscope.cn/datasets/gongfan990/cnki-clickword-captcha-dataset |

> 原始数据图片体积较大（clickWord 约 355 MB、charWord 约 14 MB，加上 Parquet 分片），因此不重复提交到 Git 仓库，请直接从以上地址下载。

---

## 1. charWord 四位数字验证码数据集

- **规模**：5,071 张，JPEG，120×40，RGB；4 位数字 0–9。
- **采集日期**：2026-12-19（927 张）/ 2026-12-20（4,144 张）。
- **完整性**：5,071 个唯一 ID、5,071 个唯一图片 SHA-256；全部可解码、尺寸正确、无缺失。
- **标签分布**：数字 0–9 各出现 1,951–2,102 次（均值 2,028）；唯一 4 位串 3,939 个，最多重复 6 次。
- **官方划分**：固定测试集 761 张；其余 4,310 张做 5 折交叉验证（每折 862），seed=42。
- **标注流程**：GPT 视觉预标注（5,071/5,071 覆盖）→ 人工审核（source=`codex+review`）→ 5 折 OOF 模型反查 + 人工复核修正 4 处形近数字误标。
- **GPT 预标注模型分布**：`gpt-6.1-terra` 4,266 · `gpt-6.2-astra` 494 · `gpt-6.3-astra` 311。
- **预标注与审核一致性**：有效 4 位输出 4,960/5,071（97.81%）；与最终审核标签完全一致 4,659/5,071（91.88%）；审核后改动 412 条；再经 OOF 纠正 4 条。
- **参考基线**：PaddleOCR 3.8 零样本 93.43%（761 张测试集）；ResNet18@80×240 5 折集成测试 100%（761/761）、OOF 100%（4,310/4,310）。详见 `finetune/charword-dataset/ocr-finetune/REPORT.md`。

```python
from datasets import load_dataset
ds = load_dataset("gong0907/cnki-charword-captcha-dataset")
print(ds)  # train 3448 / validation 862 / test 761
```

---

## 2. clickWord 点选汉字验证码数据集

- **规模**：5,884 张，PNG，310×155，RGB；每图 3 个目标汉字 + 1 个干扰字；487 字闭集（与 AJ-Captcha `HAN_ZI` 一致）。
- **采集日期**：2026-12-19（1,386 张）/ 2026-12-20（4,498 张）。
- **完整性**：5,884 个唯一 ID / SHA-256；全部可解码、尺寸正确、无缺失；`words` 与原始 `meta.json` 的 `wordList` 100% 一致。
- **标注规模**：目标框 17,652 个；修正后标注含每图 4 个字形（3 目标 + 1 干扰）紧框，共 23,536 个字形框；干扰字模板得分 ≥0.90 5,805 个（≥0.85 5,866 个）。
- **字频**：每字作为目标出现 17–70 次（均值 36.2，中位数 36）；最高「连」70，最低「团」17。
- **分布**：背景 `bg6` 2,021 / `bg8` 1,982 / `bg9` 1,881；隐藏槽位 0:1,932 / 1:1,974 / 2:1,978。
- **官方划分**：train 4,708 / val 588 / test 588（seed=42）。
- **标注纠错**：62 个样本、74 个错误框（占 1.05%）：错误框指向干扰字/非目标字形 52 个，目标字框位置互换 22 个；修正后全部框替换为背景差分像素级紧框。
- **标注来源**：`codex+review` 5,701（96.9%）· `manual` 183（3.1%）。
- **GPT 预标注**：原始记录 7,980 条（`gpt-6.1-terra` 6,908 · `gpt-6.3-astra` 637 · `gpt-6.2-astra` 435）；完整 3 框 7,678 条（96.2%），部分 302 条（3.8%）；其中 5,696 条与已发布样本对应。完整预标注字符顺序与审核标注一致 5,486/5,486，框 IoU 均值 0.9948。
- **参考基线**：背景差分 + 487 类 ResNet18 分类器 + `wordList` 约束匹配 100%（588/588）；CenterNet 检测器 + 分类器 100%（588/588）；单字分类 98.30%（test）；纯模板 99.83%。详见 `finetune/clickword-dataset/finetune/REPORT.md`。

```python
from datasets import load_dataset
ds = load_dataset("gong0907/cnki-clickword-captcha-dataset")
print(ds)  # train 4708 / validation 588 / test 588
```

---

## 3. 数据集仓库内文件结构

每个数据集仓库（HF / ModelScope 相同）包含：

```text
README.md / README.en.md          # 详细数据卡（分布、GPT 预标注、字段、基线、许可）
MANIFEST.json                     # 样本数、划分、文件 SHA-256
assets/distribution.png|.svg      # 分布概览图
annotations/
  *.jsonl                         # 原始审核标注 / 修正标注 / GPT 预标注
  annotation_corrections.json     # clickWord 62 条修正明细
  label_corrections.json / relabels.json  # charWord 4 条纠错明细
  vocab.json                      # clickWord 487 字表
splits/splits.json                # 固定划分
data/<type>/YYYY-MM-DD/<id>/      # 原图 + 清洗后的 meta.json
parquet/{train,validation,test}.parquet  # 图像字节嵌入 Parquet + 标注字段
```

- clickWord 的 `annotations/clickword.jsonl` 为原始审核标注（保留 62 条已知框错误），**训练推荐使用 `annotations/clickword.corrected.jsonl`**。
- charWord 的 `annotations/charword.jsonl` 为原始审核标注，**训练推荐使用 `annotations/charword.corrected.jsonl`**。
- clickWord 的 `meta.json` 已移除每次挑战的临时 `pageUrl`/`request`/`secretKey`/`token` 字段，不包含账号、Cookie 或会话令牌。

---

## 4. 数据集读取与本地实验环境

```python
# 读取修正后的 clickWord 标注并画框
import json
from PIL import Image, ImageDraw

rows = [json.loads(l) for l in open("annotations/clickword.corrected.jsonl", encoding="utf-8")]
r = rows[0]
im = Image.open(f"data/{r['id']}/image.png").convert("RGB")
draw = ImageDraw.Draw(im)
for b in r["boxes"]:
    draw.rectangle([b["x1"], b["y1"], b["x2"], b["y2"]], outline=(255, 0, 0), width=2)
```

若要在本仓库的 `finetune/` 中复现训练：

1. 从 Hugging Face 或 ModelScope 下载对应数据集；
2. 将 `data/` 与 `annotations/` 放到对应目录：
   - `finetune/charword-dataset/{data,annotations}`；
   - `finetune/clickword-dataset/{data,annotations}`（`annotations_corrected.jsonl` 已在 `finetune/clickword-dataset/finetune/` 中）。
3. 具体命令见 `docs/REPRODUCE.md` 与各项目 `REPORT.md`。

---

## 5. 使用声明

- 验证码原图来自 CNKI（知网）公开验证码接口，著作权归权利人所有；本数据集不主张对原图拥有新版权。
- 仅供学习、研究与教学使用，**不得用于商业用途、绕过访问控制、批量注册、爬虫滥用或任何违法活动**。
- 数据按“现状”提供，不附带任何明示或默示担保；使用者应自行遵守适用法律与目标网站服务条款。
