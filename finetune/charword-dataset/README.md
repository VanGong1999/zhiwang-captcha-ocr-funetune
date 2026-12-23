# charWord 四位数字验证码微调工作区

- 数据集（图片 + 完整标注/预标注 + Parquet）：
  - Hugging Face: https://huggingface.co/datasets/gong0907/cnki-charword-captcha-dataset
  - ModelScope: https://www.modelscope.cn/datasets/gongfan990/cnki-charword-captcha-dataset
- 微调代码与报告：`ocr-finetune/`
  - 报告：`ocr-finetune/REPORT.md`
  - 指标/图表：`ocr-finetune/reports/`
  - 固定划分：`ocr-finetune/splits.json`（test 761 + 5 折 CV 4,310，seed=42）
  - 纠错：`ocr-finetune/relabels.json`、`label_corrections.json`、`label_review.json`
  - 训练日志：`ocr-finetune/runs/**/log.json`、`ocr-finetune/logs/`
  - 模型清单（权重未提交）：`ocr-finetune/models/manifest.json`、`models/onnx/manifest.json`

## 补全本地数据以复现训练

`common.py` 按 `ROOT.parent` 定位数据集根目录，需要：

```text
finetune/charword-dataset/
  annotations/charword.jsonl      # 已包含在本仓库
  data/charword/YYYY-MM-DD/<id>/image.jpg   # 从 HF / ModelScope 下载
```

下载后把 `data/` 放到本目录（或创建符号链接）即可运行训练与评估，命令见 `ocr-finetune/REPORT.md` 与根目录 `docs/REPRODUCE.md`。

> 模型权重（`.pt` / `.onnx`）、`pretrained/`、`paddleocr-repo/`、`.venv*` 等大文件未提交；可用 `export_onnx.py` / `assemble_models.py` 重新生成。
