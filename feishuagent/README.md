# FeishuAgent 验证码集成代码（抽离版）

本目录只抽取自 FeishuAgent（桌面项目 `wechat-feishu-agent/feishuagent/feishu/li-weiyang`）中与知网四类验证码自动求解相关的部分，**不包含** FeishuAgent 的业务、飞书桥、RAG、定时任务、账号登录实现及其他无关模块。

## 目录内容

```text
feishuagent/
├── rag/
│   ├── cnki_captcha.py          # 四类验证码自动求解入口 solve_verification(page)
│   └── cnki_local_models.py     # clickWord / charWord 本地 ONNX 推理（不依赖 torch）
├── scripts/
│   └── codex_batch.py           # Codex CLI 视觉兜底调用（clickWord / charWord 回退）
├── tests/
│   ├── test_cnki_captcha.py     # clickWord / blockPuzzle / charWord 及目录页集成测试（参考）
│   ├── test_cnki_local_models.py# 本地模型真实样本推理 + 端到端联调测试
│   └── test_cnki_tencent.py     # 腾讯 TCaptcha + 真实 blockPuzzle 样本测试
├── config/
│   └── runtime.env.example      # 验证码相关环境变量模板（真实值请放 runtime.env 且勿提交）
├── docs/
│   └── feishuagent_weekly_report.md  # 相关工作周报（验证码模型微调与智能体集成）
├── integration_hooks.md         # 原 FeishuAgent 中调用 solve_verification 的接入点摘录
└── requirements-captcha.txt     # 验证码相关精简依赖
```

## 与原 FeishuAgent 的关系

原 FeishuAgent 中验证码接入点（完整文件未搬入，仅保留验证码模块与接入点摘录）：

- `rag/cnki_captcha.py`：核心求解器，统一入口 `solve_verification(page)`，按页面 URL / DOM 自动分派到：
  - `solve_clickword(page)`：点选文字
  - `solve_blockpuzzle(page)`：拼图滑块
  - `solve_charword(page)`：字符验证
  - `solve_tencent(page)`：腾讯 TCaptcha 滑块
- `rag/cnki_local_models.py`：本地微调 ONNX 模型推理；可用环境变量覆盖模型目录与阈值。
- `rag/cnki.py`、`rag/cnki_login.py`、`rag/paper_catalog.py`：在其登录等待、检索/详情页等待、目录页 `wait_for_human` 中调用 `solve_verification(page)`（摘录见 `integration_hooks.md`）。
- 失败回退链：**本地微调模型 → Codex 视觉模型 → 人工处理**；最多重试 2 次，未自行通过时不阻塞主流程，保持人工兜底。

## 使用前提

1. 安装依赖：`pip install -r requirements-captcha.txt`，并确保本机有 Chromium（Playwright）及可选的 `codex` CLI（仅在本地模型不可用/低置信度时作为视觉兜底）。
2. 将训练/导出的模型放到 `finetune/` 对应目录，或用 `CNKI_CLICKWORD_MODEL_DIR`、`CNKI_CHARWORD_MODEL_DIR` 指定模型目录。模型权重不随本仓库提交（见根 README「模型权重与大数据」）。
3. 复制 `config/runtime.env.example` 为 `config/runtime.env` 后按需填写；**不要把 `runtime.env`、Cookie、账号密码、API Key 提交到 Git**。`cnki_local_models.py` 也会读取环境变量（优先级高于 `runtime.env`）。

## 测试说明

- `tests/test_cnki_local_models.py` 与 `tests/test_cnki_tencent.py` 主要面向 `rag.cnki_captcha` / `rag.cnki_local_models`，在抽取后的目录中可通过 `PYTHONPATH=feishuagent` 运行（缺少真实图片/模型权重时相应用例会自动跳过）。
- `tests/test_cnki_captcha.py` 原文件还引用了完整 FeishuAgent 的 `rag.cnki`、`rag.paper_catalog` 等模块，本仓库仅作参考保留；在完整 FeishuAgent 仓库中运行。
- 数据/模型路径可通过 `CNKI_CLICKWORD_DATASET_DIR`、`CNKI_CHARWORD_DATASET_DIR`、`CNKI_BLOCKPUZZLE_DIR` 覆盖。
