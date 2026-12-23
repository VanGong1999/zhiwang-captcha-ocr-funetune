# 隐私与安全说明

本仓库只包含验证码采集、标注、微调、本地推理与 FeishuAgent 集成相关的代码、报告和小型实验产物，**不包含任何真实密钥、Cookie、账号或隐私数据**。

## 已做的处理

- 所有凭据通过 `.env.example` / `feishuagent/config/runtime.env.example` 给出空白模板；真实值放在本地 `.env` 或 `config/runtime.env`，已写入 `.gitignore`。
- 不从 FeishuAgent 搬运与验证码无关的业务代码、飞书应用凭据、RAG 数据、用户资料或系统配置。
- 不包含 `cnki-cookies.json`、浏览器 `storage-state`、Chrome Cookie 数据库、登录会话等文件；`collector/extract-cookies.mjs` 只保留本机导出工具，不含任何 Cookie 值。
- 已发布的数据集对 clickWord `meta.json` 清洗了每次挑战的临时 `pageUrl` / `request` / `response.data.secretKey` / `response.data.token` 字段。
- 测试文件中的合成数据/假 Cookie 仅用于本地单测，不是真实凭据。

## 提交前自查建议

```bash
# 确认没有敏感文件被追踪
git ls-files | grep -Ei '\.env$|cookies|storage-state|runtime\.env$|\.pem$|\.key$'
# 扫描潜在密钥（按需调整）
grep -rInE 'sk-[A-Za-z0-9_-]{12,}|hf_[A-Za-z0-9]{15,}|ms-[0-9a-f-]{20,}|api[_-]?key\s*[:=]\s*[^[:space:]]' \
  --exclude-dir=.git --exclude-dir=node_modules --exclude='*.pyc' .
```

## 使用边界

- 验证码原图、采集数据与相关模型仅用于**合法授权的学习、研究与教学**场景。
- 不得用于绕过访问控制、批量注册、爬虫滥用、商业采集或任何违法用途；请遵守 CNKI 服务条款与适用法律。
- 如权利人认为仓库内容不妥，请联系作者删除相关内容。
