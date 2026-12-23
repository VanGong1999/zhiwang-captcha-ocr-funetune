# FeishuAgent 验证码接入点摘录

> 以下为原 FeishuAgent（`feishu/li-weiyang`）中调用验证码求解器的关键位置摘录，完整业务文件未搬入本仓库。

## 1. 统一调度入口

`rag/cnki_captcha.py` 末尾的 `solve_verification(page)` 依次判断页面类型：

```python
def solve_verification(page):
    """当前验证页是已支持的 clickWord / blockPuzzle / charWord / 腾讯滑块时自动求解；否则或失败返回 False。"""
    if is_clickword(page):
        return solve_clickword(page)
    if is_blockpuzzle(page):
        return solve_blockpuzzle(page)
    if is_charword(page):
        return solve_charword(page)
    if is_tencent_captcha(page):
        return solve_tencent(page)
    return False
```

判定依据：

| 类型 | 判定 |
|---|---|
| clickWord | URL 路径以 `/verify/` 开头且 query `captchaType=clickWord` |
| blockPuzzle | URL 路径以 `/verify/` 开头且 query `captchaType=blockPuzzle` |
| charWord | URL 路径以 `/verify/` 开头且 query `captchaType=charWord` |
| 腾讯 TCaptcha | 页面可见 `.tencent-captcha-dy__verify-bg-img`、`__fg-item`、`__image-area`、`__slider-block` 四类元素 |

## 2. 登录等待期间求解（`rag/cnki.py`）

`_wait_for_login_state` 在等待登录状态时检测安全验证并先尝试自动求解：

```python
def _wait_for_login_state(page, timeout):
    deadline = time.monotonic() + timeout / 1000
    while time.monotonic() < deadline:
        try:
            if signed_in(page):
                return True
            needs_verify = verification_required(page)
        except Exception:
            needs_verify = False
        if needs_verify:
            try:
                from .cnki_captcha import solve_verification
                solved = solve_verification(page)
            except Exception:
                solved = False
            if solved:
                page.wait_for_timeout(200)
                continue
        ...
```

首页登录体检（`rag/cnki_login.py` 的 `check_home`）同样在 `verification_required(page)` 为真时调用：

```python
if verification_required(page):
    try:
        from .cnki_captcha import solve_verification
        if solve_verification(page):
            page.wait_for_timeout(200)
            continue
    except Exception:
        pass
    info.update(verification_required=True, failure_reason="知网要求人工安全验证")
    break
```

## 3. 检索 / 详情页验证处理（`rag/cnki.py`）

`_handle_verification` 在检索与详情页遇到验证时自动求解，失败才抛出需人工异常：

```python
def _handle_verification(page, stage):
    from .cnki_captcha import solve_verification
    if solve_verification(page):
        return
    raise CitationError(stage, "verification", "知网要求人工验证，本次查询已暂停。", "unavailable")
```

`_wait_for_page` 与 `search_journals` 在等待结果页/检索后都会检查 `verification_required(page)` 并进入 `_handle_verification`。

## 4. 目录页人工等待前先自动求解（`rag/paper_catalog.py`）

`wait_for_human` 先尝试自动求解；失败才把页面带到前台并通知运维人工处理：

```python
def wait_for_human(self, number):
    from .cnki_captcha import solve_verification
    if solve_verification(self.page):
        if self.verify_account and not self.verify_account():
            return "login"
        return ""
    self.page.bring_to_front()
    self.blocks += 1
    ...
    self.notify(number)
    ...
```

## 5. 本地模型目录与阈值（`rag/cnki_local_models.py`）

`cnki_local_models.py` 通过 `_setting()` 读取环境变量或 `config/runtime.env`：

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `CNKI_CLICKWORD_MODEL_DIR` | `<repo>/finetune/clickword-dataset/finetune/models` | clickWord 模型目录（含 `onnx/manifest.json` 与 `assets/`） |
| `CNKI_CHARWORD_MODEL_DIR` | `<repo>/finetune/charword-dataset/ocr-finetune/models/onnx` | charWord ONNX 模型目录（含 `manifest.json` 与 10 个 CV `.onnx`） |
| `CNKI_CLICKWORD_MIN_CONF` | `0.60` | clickWord 全局匹配后验置信度阈值 |
| `CNKI_CLICKWORD_MIN_MARGIN` | `0.50` | clickWord 最优/次优匹配得分差阈值 |
| `CNKI_CHARWORD_MIN_CONF` | `0.40` | charWord 4 位联合置信度阈值 |

> 说明：本仓库抽离版把默认模型路径改成了相对本仓库 `finetune/` 的路径；在完整 FeishuAgent 部署中仍可用环境变量/`runtime.env` 覆盖为任意本地路径。
