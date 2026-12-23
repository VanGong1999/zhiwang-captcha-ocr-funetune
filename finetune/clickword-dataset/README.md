# clickWord 点选汉字验证码微调工作区

- 数据集（图片 + 完整标注/预标注 + Parquet）：
  - Hugging Face: https://huggingface.co/datasets/gong0907/cnki-clickword-captcha-dataset
  - ModelScope: https://www.modelscope.cn/datasets/gongfan990/cnki-clickword-captcha-dataset
- 微调代码与报告：`finetune/`
  - 报告：`finetune/REPORT.md`
  - 指标/复核图：`finetune/reports/`（`metrics_summary.json`、`e2e_*.json`、`annotation_fixes_*.png`）
  - 修正后标注：`finetune/annotations_corrected.jsonl`（4 字形紧框 + 目标/干扰字）
  - 纠错明细：`finetune/annotation_corrections.json`
  - 字形恢复数据：`finetune/glyphs6.jsonl`
  - 划分/字表/背景映射：`finetune/splits.json`、`vocab.json`、`bg_map.json`
  - 训练日志：`finetune/runs/*/log.json`、`finetune/logs/`
  - 模型清单（权重未提交）：`finetune/models/manifest.json`、`finetune/models/onnx/manifest.json`
- 生成器资产：`backgrounds/bg6|bg8|bg9.png`、`fonts/WenQuanZhengHei.ttf`

## 补全本地数据以复现训练

脚本按 `ROOT.parent`（即本目录）定位数据集根目录，需要：

```text
finetune/clickword-dataset/
  annotations/clickword.jsonl      # 已包含在本仓库
  backgrounds/bg6.png|bg8.png|bg9.png  # 已包含
  fonts/WenQuanZhengHei.ttf        # 已包含
  data/clickword/YYYY-MM-DD/<id>/image.png  # 从 HF / ModelScope 下载
```

从 Hugging Face / ModelScope 下载后把 `data/` 放到本目录（或创建符号链接）即可复现训练/评估，命令见 `finetune/REPORT.md` 与根目录 `docs/REPRODUCE.md`。

> 模型权重（`.pt` / `.onnx`）、`synth_crops/`、`synth_images/`、`real_cache/`、`sprite_bank.pkl`、`char_scores.npy` 等大文件未提交；训练与导出脚本可重新生成。
