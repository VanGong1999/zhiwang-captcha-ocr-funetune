# clickWord 标注页面

用于标注 `clickword` 验证码的汉字位置，数据直接读 SSD 上的采集结果，标注也写回 SSD。

## 启动

```bash
cd collector
node annotator/server.mjs            # 或 npm run annotate
# 打开 http://127.0.0.1:8765
```

- 读取：`collector/data/clickword/*/*/{image.png,meta.json}`（每次刷新列表都会重新扫描，新采集的样本会出现）
- 写入：`collector/annotations/clickword.jsonl`（每行一个样本，按 id 去重保存）
- **后台预标注**：服务默认给 clickword、charword 各启动 3 个并发 worker，按顺序把「未标注且还没有预标注」的样本提前用 Codex 标好，写入 `*-predictions.jsonl` 缓存；页面每 5 秒同步，翻到这些样本时直接带着待审核的框/文字，无需等待识别。并发数用 `--prefetch-workers <n>` 调整（默认 3，上限 16），`--prefetch off` 可关闭；单张失败会冷却 1 分钟后重试，最多 3 次。
- 可选参数：`--port`、`--data`、`--annotations`、`--model`、`--effort`（low/medium/high，默认 medium）、`--timeout`、`--prefetch`、`--prefetch-workers`
- 推荐速度/准确率组合：`node annotator/server.mjs --model gpt-6.1-terra --effort low`（实测已审核样本 clickword、charword 均 3/3 正确，约 11–21s/张）

## 怎么标注

1. 打开页面默认跳到第一张未标注样本；列表每 5 秒自动同步新采集的样本（也可点「刷新列表」立即同步）。
2. 页面中间是 3 倍放大的验证码图，右侧列出 3 个目标字（按提示「请依次单击」的顺序，红/绿/蓝分别对应 1/2/3）。
3. **自动预标注**：打开未标注且没有预标注的样本时，页面会自动调用 Codex 视觉自动标出 3 个框，状态显示「待审核」；框只是预填，**不会自动保存**，你核对/调整后按 Enter 才写入正式标注（`source` 记为 `codex+review`）。预标注结果缓存在 `annotations/clickword-predictions.jsonl`，再次打开直接加载不重复请求；也可以按 `A` 重新自动标注。识别失败或只找到部分字时，手动点选补全即可。
4. 在图片上**单击目标字中心** → 自动生成默认 34×34 的框（也可按住鼠标拖拽直接画框；缩放某个框后会自动记住新尺寸，后续单击沿用）。
5. 核对/调整：
   - 拖动框内部移动；拖四角手柄缩放；鼠标滚轮缩放框；方向键 1px 微调（Shift 5px）
   - `1/2/3` 切换当前目标字；`Delete` 删除当前框；「清除本张」清空
   - 三个字都框好后按 **Enter** 或点「保存并下一张」
6. 顶部可上一张/下一张、输入序号跳转、「跳到未标注」、「只看未标注」、「刷新列表」。

快捷键：`1/2/3` 选目标字，`Enter` 保存并下一张，`A` 自动标注，`S` 跳过，`Delete` 删除框，方向键微调，`Esc` 取消拖拽。

## 字符验证码（charWord）标注页

`http://127.0.0.1:8765/charword`（clickWord 页右上角有入口链接）：

- 显示 `data/charword/<日期>/<时分秒>_<id>/image.jpg`（120×40，放大 5 倍显示），每 5 秒自动同步新采集样本。
- 打开未标注且没有预识别的样本时，自动把图片放大 4 倍调用 Codex 视觉转录 4 位字符作为「待审核」填进输入框，**不自动保存**；你核对/修改后按 Enter 才写入 `annotations/charword.jsonl`（`text` 为 2–12 位数字/字母，`source=codex+review` 或 `manual`）。
- 预识别结果缓存在 `annotations/charword-predictions.jsonl`，再打开直接加载；按 `A` 可重新识别，`S` 跳过，支持上一张/下一张/跳转/跳到未标注/只看未标注/刷新列表。

## 标注文件格式

`clickword.jsonl` 一行：

```json
{"id":"clickword/2026-12-19/173252_47eea279","words":["啦","越","响"],"width":310,"height":155,
 "imageSha256":"...","boxes":[{"char":"啦","x1":55.3,"y1":32,"x2":99.3,"y2":76}, ...],
 "source":"codex+review","annotatedAt":"2026-12-19T19:40:00.000Z"}
```

- `boxes` 顺序与 `words` 一致，坐标是原图（310×155）像素，左上角为原点。
- `source`：`manual` 或 `codex+review`（用过自动标注后保存）。
- 导出 YOLO：

```bash
node annotator/export-yolo.mjs
# 输出到 collector/annotations/yolo-clickword/
#   images/  labels/  classes.txt（只有 class 0 "char"）  chars.jsonl（每个框对应的字符）
```

检测模型只负责找「所有汉字」框；按 `wordList` 匹配字符还需一个分类器或用 `chars.jsonl` 训练/匹配。

## 自动标注的提示词与模型

页面按钮与后台预标注内部调用本机 `codex` CLI（与项目其它 Codex 调用相同的参数）。不传 `--model` 时取 `~/.codex/config.toml` 的默认模型（当前 `gpt-6.3-astra`），`reasoning_effort` 默认 `medium`；可用 `--model` / `--effort` 覆盖（实测 `gpt-6.1-terra` + `low` 更快且准确）。

使用的提示词（`server.mjs` 中 `autoLabelPrompt`，图已由页面 canvas 放大 3 倍为 930×465）：

```text
这是一张知网点选文字图片（930x465，由原图 310x155 放大 3 倍）。图中有若干散落的彩色汉字，每个字占独立区域，颜色、字体和大小各不相同，背景是照片。
请找出目标汉字 ["啦","越","响"]，按给定顺序返回每个字在图中的外接矩形（紧贴整个字形，四周最多留 2 像素）。
坐标以所给图片左上角为原点，x 向右 0 到 930，y 向下 0 到 465，单位像素。
只输出 JSON：{"boxes":[{"char":"啦","x1":0,"y1":0,"x2":0,"y2":0}, ...]}；某个目标字无法确认时该位置用 null。不要输出解释或 Markdown。
```

要点：
- 用**外接矩形框**而不是单点，框紧贴整个字形；
- 明确给出放大后的像素坐标系，避免模型返回归一化或猜尺寸；
- 要求按目标字顺序输出、无法确认返回 `null`；服务端会校验 `char` 匹配、坐标范围和框大小（原图 6–130 像素）后才交给页面。
- 若要离线批量自动标，可把同一个提示词换成支持视觉的本地模型（如 Qwen2.5-VL / Qwen3-VL via MLX/Ollama），输出同样的 `{"boxes":[...]}` JSON 即可替换 `recognize_clickword` 或这里的请求。
