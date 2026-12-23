"""知网安全验证的自动求解（clickWord 点选文字 / blockPuzzle 拼图滑块 / charWord 字符 / 腾讯滑块）。

- clickWord：读取点选图和三字提示，优先用本地微调模型（背景差分/CenterNet 检测 + 487 类分类器
  + 字体模板 + wordList 约束匹配）给出坐标，不可用或置信度不足时回退 Codex 视觉模型。
- blockPuzzle：读取底图与拼图块做归一化互相关匹配，得到水平偏移后拖动滑块。
- charWord：读取字符验证图，优先用本地微调模型（10 折 ResNet18 ONNX 集成）识别 4 位数字，
  不可用或置信度不足时回退 Codex 视觉模型；填入输入框并点击确定。
- 腾讯滑块（登录页 TCaptcha 拼图）：读取滑块与拼图 DOM 几何，用拼图轮廓环在底图梯度上的互相关
  定位缺口并拖动滑块，以 cap_union_new_verify 成功响应判定。
成功的判定是页面自身提交校验并跳回 returnUrl；其他类型、任何一步不确定或未通过都返回
False，由调用方沿用原有暂停/人工处理流程。
"""
import base64
import io
import json
import logging
import math
import re
import subprocess
import time
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import Error as BrowserError, TimeoutError as BrowserTimeout

from scripts import codex_batch

VERIFY_PREFIX = '/verify/'
IMAGE_SELECTOR = '.verify-img-panel img'
SCALE = 3
ATTEMPTS = 2
LOAD_TIMEOUT_MS = 8000
NAV_TIMEOUT_MS = 12000


def is_clickword(page):
    parts = urlsplit(page.url)
    return (parts.path.startswith(VERIFY_PREFIX)
            and parse_qs(parts.query).get('captchaType') == ['clickWord'])


def is_blockpuzzle(page):
    parts = urlsplit(page.url)
    return (parts.path.startswith(VERIFY_PREFIX)
            and parse_qs(parts.query).get('captchaType') == ['blockPuzzle'])


def is_charword(page):
    parts = urlsplit(page.url)
    return (parts.path.startswith(VERIFY_PREFIX)
            and parse_qs(parts.query).get('captchaType') == ['charWord'])


def _read_challenge(page, *, previous_src=None, timeout_ms=LOAD_TIMEOUT_MS, scale=SCALE):
    deadline = time.monotonic() + timeout_ms / 1000
    while time.monotonic() < deadline:
        if not is_clickword(page):
            return None
        try:
            info = page.evaluate("""([selector, scale]) => {
                const img = document.querySelector(selector);
                if (!img || !img.complete || !img.naturalWidth || !img.src.startsWith('data:image/')) return null;
                const match = (document.body?.innerText || '').match(/请依次(?:单击|点击)【([^】]+)】/);
                if (!match) return null;
                const c = document.createElement('canvas');
                c.width = img.naturalWidth * scale;
                c.height = img.naturalHeight * scale;
                const ctx = c.getContext('2d');
                ctx.imageSmoothingEnabled = true;
                ctx.drawImage(img, 0, 0, c.width, c.height);
                return {src: img.src, words: match[1], width: img.naturalWidth,
                        height: img.naturalHeight, scaled: c.toDataURL('image/png')};
            }""", [IMAGE_SELECTOR, scale])
        except BrowserError:
            info = None
        if info and info['src'] != previous_src:
            words = [w.strip() for w in re.split(r'[,，、\s]+', info['words']) if w.strip()]
            if words:
                try:
                    image = base64.b64decode(info['scaled'].split(',', 1)[1])
                except (IndexError, ValueError):
                    return None
                return {'src': info['src'], 'words': words, 'width': info['width'],
                        'height': info['height'], 'scaled_image': image, 'scale': scale}
        page.wait_for_timeout(200)
    return None


def _valid_points(points, count, width, height):
    if not isinstance(points, (list, tuple)) or len(points) != count:
        return None
    result = []
    for point in points:
        try:
            x, y = point
        except (TypeError, ValueError):
            return None
        if (isinstance(x, bool) or isinstance(y, bool)
                or not isinstance(x, (int, float)) or not isinstance(y, (int, float))):
            return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        if x < 0 or y < 0 or x > width or y > height:
            return None
        result.append((float(x), float(y)))
    return result


def _recognize_clickword_codex(challenge):
    """让 Codex 视觉定位目标汉字，返回原图坐标系中按提示顺序排列的点；失败返回 None。"""
    words = challenge['words']
    width, height = challenge['width'], challenge['height']
    scale = challenge.get('scale', SCALE)
    big_width, big_height = width * scale, height * scale
    prompt = (
        f'这是一张包含若干散落汉字的图片（{big_width}x{big_height}，由 {width}x{height} 放大 {scale} 倍）。'
        f'请找出其中的目标汉字 {json.dumps(words, ensure_ascii=False)}，按给定顺序返回每个字在原图中的中心点像素坐标：'
        f'x 从左到右 0 到 {big_width}，y 从上到下 0 到 {big_height}。'
        '可以先把图中清晰可见的汉字全部列出再匹配。只输出 JSON：'
        '{"points":[{"char":"字","x":0,"y":0}, ...]}。无法确定时返回 {"points":[]}。'
    )
    settings = {'model': None, 'reasoning_effort': 'medium', 'timeout_seconds': 45}
    try:
        answer = codex_batch.call_codex(prompt, '知网点选识别', settings,
                                        image=challenge['scaled_image'])
        data = json.loads(answer)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        logging.getLogger(__name__).warning('知网点选验证自动识别未完成（%s）', type(exc).__name__)
        return None
    raw = data.get('points') if isinstance(data, dict) else None
    if not isinstance(raw, list) or len(raw) != len(words):
        return None
    points = []
    for word, item in zip(words, raw):
        if not isinstance(item, dict) or item.get('char') != word:
            return None
        x, y = item.get('x'), item.get('y')
        if (isinstance(x, bool) or isinstance(y, bool)
                or not isinstance(x, (int, float)) or not isinstance(y, (int, float))):
            return None
        if not (math.isfinite(x) and math.isfinite(y)) or x < 0 or y < 0 or x > big_width or y > big_height:
            return None
        points.append((x / scale, y / scale))
    return points


def recognize_clickword(challenge):
    """优先用本地 clickWord 微调模型；不可用或置信度不足时回退 Codex 视觉识别。"""
    try:
        from .cnki_local_models import recognize_clickword as local_recognize
        points = local_recognize(challenge)
        if points:
            return points
    except Exception as exc:
        logging.getLogger(__name__).debug('本地 clickWord 模型不可用，回退视觉模型：%s', type(exc).__name__)
    return _recognize_clickword_codex(challenge)


def _click_points(page, challenge, points, *, pause_ms=180):
    try:
        image = page.locator(IMAGE_SELECTOR).first
        image.scroll_into_view_if_needed(timeout=2000)
        box = image.bounding_box()
    except BrowserError:
        return False
    if not box or box['width'] <= 0 or box['height'] <= 0:
        return False
    try:
        for x, y in points:
            page.mouse.click(box['x'] + x * box['width'] / challenge['width'],
                             box['y'] + y * box['height'] / challenge['height'])
            page.wait_for_timeout(pause_ms)
    except BrowserError:
        return False
    return True


def _wait_for_result(page, previous_src, *, timeout_ms=NAV_TIMEOUT_MS):
    """等待成功跳转（返回 True）或失败后刷新出新题（返回 False）。"""
    deadline = time.monotonic() + timeout_ms / 1000
    while time.monotonic() < deadline:
        if VERIFY_PREFIX not in urlsplit(page.url).path:
            return True
        try:
            refreshed = page.evaluate("""([selector, previous]) => {
                const img = document.querySelector(selector);
                return !!img && img.src !== previous && img.complete && img.naturalWidth > 0;
            }""", [IMAGE_SELECTOR, previous_src])
        except BrowserError:
            refreshed = False
        if refreshed:
            return False
        page.wait_for_timeout(150)
    return VERIFY_PREFIX not in urlsplit(page.url).path


def solve_clickword(page, *, recognize=None, attempts=ATTEMPTS,
                    load_timeout_ms=LOAD_TIMEOUT_MS, nav_timeout_ms=NAV_TIMEOUT_MS):
    """若当前是 clickWord 验证页则自动识别并点选；成功（已离开验证页）返回 True。"""
    if not is_clickword(page):
        return False
    recognize = recognize or recognize_clickword
    previous_src = None
    for attempt in range(attempts):
        challenge = _read_challenge(page, previous_src=previous_src, timeout_ms=load_timeout_ms)
        if not challenge:
            return False
        previous_src = challenge['src']
        try:
            points = recognize(challenge)
        except (BrowserError, OSError, RuntimeError, ValueError, subprocess.SubprocessError):
            points = None
        points = _valid_points(points, len(challenge['words']), challenge['width'], challenge['height'])
        if not points:
            logging.getLogger(__name__).warning('知网点选验证自动识别未成功，转人工处理')
            return False
        if not _click_points(page, challenge, points):
            return False
        if _wait_for_result(page, previous_src, timeout_ms=nav_timeout_ms):
            logging.getLogger(__name__).info('知网点选验证自动识别通过')
            return True
        if attempt + 1 < attempts:
            page.wait_for_timeout(500)
    logging.getLogger(__name__).warning('知网点选验证自动识别未通过，转人工处理')
    return False


BLOCKPUZZLE_JS = r"""() => {
    const imgs = [...document.querySelectorAll('img')]
      .filter((i) => i.src && i.src.startsWith('data:image/') && i.complete && i.naturalWidth);
    if (imgs.length < 2) return null;
    imgs.sort((a, b) => b.naturalWidth - a.naturalWidth);
    const bgImg = imgs[0], pieceImg = imgs[1];
    const W = bgImg.naturalWidth, H = bgImg.naturalHeight;
    const PW = pieceImg.naturalWidth, PH = pieceImg.naturalHeight;
    if (!(W > PW) || PW < 8 || PH < 8) return null;
    const cv = document.createElement('canvas');
    cv.width = W; cv.height = H;
    const cctx = cv.getContext('2d');
    cctx.drawImage(bgImg, 0, 0);
    const bgd = cctx.getImageData(0, 0, W, H).data;
    const pc = document.createElement('canvas');
    pc.width = PW; pc.height = PH;
    const pctx = pc.getContext('2d');
    pctx.drawImage(pieceImg, 0, 0);
    const pcd = pctx.getImageData(0, 0, PW, PH).data;
    const gray = (d, i) => 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
    const mask = [], vals = [];
    for (let y = 0; y < PH; y++) {
      for (let x = 0; x < PW; x++) {
        if (pcd[(y * PW + x) * 4 + 3] > 20) {
          mask.push([x, y]);
          vals.push(gray(pcd, (y * PW + x) * 4));
        }
      }
    }
    if (mask.length < 50) return null;
    const vmean = vals.reduce((a, b) => a + b, 0) / vals.length;
    const vd = vals.map((v) => v - vmean);
    const vnorm = Math.sqrt(vd.reduce((a, b) => a + b * b, 0));
    if (vnorm < 1e-6) return null;
    let best = [-2, 0], second = [-2, 0];
    for (let L = 0; L <= W - PW; L++) {
      let sum = 0, sum2 = 0, cross = 0;
      for (let k = 0; k < mask.length; k++) {
        const x = mask[k][0], y = mask[k][1];
        const v = gray(bgd, (y * W + (L + x)) * 4);
        sum += v; sum2 += v * v; cross += v * vd[k];
      }
      const n = mask.length;
      const denom = vnorm * Math.sqrt(Math.max(0, sum2 - sum * sum / n));
      const sc = denom > 1e-6 ? cross / denom : -1;
      if (sc > best[0]) { second = best; best = [sc, L]; }
      else if (sc > second[0]) { second = [sc, L]; }
    }
    const r = (el) => {
      const b = el.getBoundingClientRect();
      return { x: b.x, y: b.y, width: b.width, height: b.height };
    };
    const block = document.querySelector('.verify-move-block');
    if (!block) return null;
    const bgRect = r(bgImg), pieceRect = r(pieceImg), blockRect = r(block);
    return {
      bgSrc: bgImg.src, bgWidth: W, bgHeight: H,
      pieceRel: pieceRect.x - bgRect.x, block: blockRect,
      best: best, second: second,
    };
}"""


def _blockpuzzle_challenge(page, *, previous_bg=None, timeout_ms=LOAD_TIMEOUT_MS):
    deadline = time.monotonic() + timeout_ms / 1000
    while time.monotonic() < deadline:
        if not is_blockpuzzle(page):
            return None
        try:
            data = page.evaluate(BLOCKPUZZLE_JS)
        except BrowserError:
            data = None
        if (data and data['bgSrc'] != previous_bg and data['block']['width'] > 0
                and data['pieceRel'] >= 0):
            return data
        page.wait_for_timeout(200)
    return None


def _blockpuzzle_prepare_drag(page, block, dx, *, steps=15, step_ms=20):
    sx = block['x'] + block['width'] / 2
    sy = block['y'] + block['height'] / 2
    try:
        page.mouse.move(sx, sy)
        page.mouse.down()
        for i in range(1, steps + 1):
            page.mouse.move(sx + dx * i / steps, sy)
            page.wait_for_timeout(step_ms)
    except BrowserError:
        try:
            page.mouse.up()
        except BrowserError:
            pass
        return False
    return True


def solve_blockpuzzle(page, *, attempts=ATTEMPTS, load_timeout_ms=LOAD_TIMEOUT_MS,
                      nav_timeout_ms=NAV_TIMEOUT_MS):
    """若当前是 blockPuzzle 滑块验证页，用像素匹配求缺口 x 并拖动滑块；成功离开验证页返回 True。"""
    if not is_blockpuzzle(page):
        return False
    previous_bg = None
    for attempt in range(attempts):
        challenge = _blockpuzzle_challenge(page, previous_bg=previous_bg, timeout_ms=load_timeout_ms)
        if not challenge or challenge['best'][0] < 0.25:
            logging.getLogger(__name__).warning('知网拼图验证自动识别未成功，转人工处理')
            return False
        previous_bg = challenge['bgSrc']
        dx = max(0.0, challenge['best'][1] - challenge['pieceRel'])
        page.wait_for_timeout(500)
        if not _blockpuzzle_prepare_drag(page, challenge['block'], dx):
            return False
        try:
            with page.expect_response(lambda r: '/verify-api/web/check' in r.url,
                                      timeout=10000) as info:
                page.mouse.up()
            body = info.value.json()
            ok = bool(body.get('success') and isinstance(body.get('data'), dict)
                      and body['data'].get('result') is True)
        except BrowserError:
            try:
                page.mouse.up()
            except BrowserError:
                pass
            return False
        if ok:
            deadline = time.monotonic() + nav_timeout_ms / 1000
            while time.monotonic() < deadline:
                if VERIFY_PREFIX not in urlsplit(page.url).path:
                    logging.getLogger(__name__).info('知网拼图验证自动识别通过')
                    return True
                page.wait_for_timeout(150)
            return False
        if attempt + 1 < attempts:
            page.wait_for_timeout(400)
    logging.getLogger(__name__).warning('知网拼图验证自动识别未通过，转人工处理')
    return False




CHARWORD_SCALE = 4


def _read_charword(page, *, previous_src=None, timeout_ms=LOAD_TIMEOUT_MS, scale=CHARWORD_SCALE):
    deadline = time.monotonic() + timeout_ms / 1000
    while time.monotonic() < deadline:
        if not is_charword(page):
            return None
        try:
            info = page.evaluate("""([scale]) => {
                const img = document.querySelector('.verify-img-panel img');
                const input = document.querySelector('.verify-input');
                if (!img || !input || !img.complete || !img.naturalWidth
                        || !img.src.startsWith('data:image/')) return null;
                const c = document.createElement('canvas');
                c.width = img.naturalWidth * scale;
                c.height = img.naturalHeight * scale;
                const ctx = c.getContext('2d');
                ctx.imageSmoothingEnabled = true;
                ctx.drawImage(img, 0, 0, c.width, c.height);
                return {src: img.src, width: img.naturalWidth, height: img.naturalHeight,
                        scaled: c.toDataURL('image/png')};
            }""", [scale])
        except BrowserError:
            info = None
        if info and info['src'] != previous_src:
            try:
                image = base64.b64decode(info['scaled'].split(',', 1)[1])
            except (IndexError, ValueError):
                return None
            return {'src': info['src'], 'width': info['width'], 'height': info['height'],
                    'scaled_image': image, 'scale': scale}
        page.wait_for_timeout(200)
    return None


def _recognize_charword_codex(challenge):
    width, height = challenge['width'], challenge['height']
    scale = challenge.get('scale', CHARWORD_SCALE)
    prompt = (
        f'这是一张字符验证码图片（{width * scale}x{height * scale}，原图 {width}x{height} 放大 {scale} 倍）。'
        '图中是若干数字或英文字母，带干扰线和噪点。请逐字转录图中字符（只保留数字和字母），'
        '只输出 JSON：{"text":"转录结果"}。'
    )
    settings = {'model': None, 'reasoning_effort': 'low', 'timeout_seconds': 30}
    try:
        answer = codex_batch.call_codex(prompt, '知网字符验证识别', settings,
                                        image=challenge['scaled_image'])
        data = json.loads(answer)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        logging.getLogger(__name__).warning('知网字符验证自动识别未完成（%s）', type(exc).__name__)
        return None
    text = data.get('text') if isinstance(data, dict) else None
    if not isinstance(text, str):
        return None
    text = ''.join(text.split())
    if not re.fullmatch(r'[0-9A-Za-z]{2,12}', text):
        return None
    return text


def recognize_charword(challenge):
    """优先用本地 charWord 微调模型；不可用或置信度不足时回退 Codex 视觉识别。"""
    try:
        from .cnki_local_models import recognize_charword as local_recognize
        text = local_recognize(challenge)
        if isinstance(text, str) and re.fullmatch(r'[0-9A-Za-z]{2,12}', text):
            return text
    except Exception as exc:
        logging.getLogger(__name__).debug('本地 charWord 模型不可用，回退视觉模型：%s', type(exc).__name__)
    return _recognize_charword_codex(challenge)


def solve_charword(page, *, recognize=None, attempts=ATTEMPTS, load_timeout_ms=LOAD_TIMEOUT_MS,
                   nav_timeout_ms=NAV_TIMEOUT_MS):
    """若当前是 charWord 字符验证页，识别字符填入并点击确定；成功后离开验证页返回 True。"""
    if not is_charword(page):
        return False
    recognize = recognize or recognize_charword
    previous_src = None
    for attempt in range(attempts):
        challenge = _read_charword(page, previous_src=previous_src, timeout_ms=load_timeout_ms)
        if not challenge:
            return False
        previous_src = challenge['src']
        try:
            text = recognize(challenge)
        except (BrowserError, OSError, RuntimeError, ValueError, subprocess.SubprocessError):
            text = None
        if not isinstance(text, str) or not re.fullmatch(r'[0-9A-Za-z]{2,12}', text.strip()):
            logging.getLogger(__name__).warning('知网字符验证自动识别未成功，转人工处理')
            return False
        text = text.strip()
        try:
            page.locator('.verify-input').fill(text)
            with page.expect_response(lambda r: '/verify-api/web/check' in r.url,
                                      timeout=10000) as info:
                page.locator('.verify-btn').click()
            body = info.value.json()
            ok = bool(body.get('success') and isinstance(body.get('data'), dict)
                      and body['data'].get('result') is True)
        except BrowserError:
            return False
        if ok:
            deadline = time.monotonic() + nav_timeout_ms / 1000
            while time.monotonic() < deadline:
                if VERIFY_PREFIX not in urlsplit(page.url).path:
                    logging.getLogger(__name__).info('知网字符验证自动识别通过')
                    return True
                page.wait_for_timeout(150)
            return False
        if attempt + 1 < attempts:
            page.wait_for_timeout(400)
    logging.getLogger(__name__).warning('知网字符验证自动识别未通过，转人工处理')
    return False


# ---------------------------------------------------------------------------
# 腾讯 TCaptcha 滑块（登录页 / 首页弹层）
# ---------------------------------------------------------------------------

_TENCENT_ELEMENTS = (
    '.tencent-captcha-dy__verify-bg-img',
    '.tencent-captcha-dy__fg-item',
    '.tencent-captcha-dy__image-area',
    '.tencent-captcha-dy__slider-block',
)


def is_tencent_captcha(page):
    try:
        return bool(page.evaluate("""(selectors) => {
            const vis = el => {
                if (!el) return false;
                const b = el.getBoundingClientRect();
                if (!(b.width > 0 && b.height > 0)) return false;
                const s = getComputedStyle(el);
                if (s.display === 'none' || s.visibility === 'hidden' || parseFloat(s.opacity || '1') <= 0.05) return false;
                return typeof el.checkVisibility === 'function'
                    ? el.checkVisibility({opacityProperty: true, visibilityProperty: true}) : true;
            };
            return selectors.every(s => vis(document.querySelector(s)));
        }""", list(_TENCENT_ELEMENTS)))
    except BrowserError:
        return False


def _tencent_challenge(page, *, previous_bg=None, timeout_ms=LOAD_TIMEOUT_MS):
    deadline = time.monotonic() + timeout_ms / 1000
    while time.monotonic() < deadline:
        try:
            data = page.evaluate("""() => {
                const gs = e => getComputedStyle(e);
                const ex = s => { const m = (s || '').match(/url\\("?([^")]+)"?\\)/); return m ? m[1] : ''; };
                const q = s => document.querySelector(s);
                const bgEl = q('.tencent-captcha-dy__verify-bg-img');
                const fg = q('.tencent-captcha-dy__fg-item');
                const area = q('.tencent-captcha-dy__image-area');
                const block = q('.tencent-captcha-dy__slider-block');
                if (!bgEl || !fg || !area || !block) return null;
                const rect = e => { const b = e.getBoundingClientRect(); return {x: b.x, y: b.y, w: b.width, h: b.height}; };
                const fr = rect(fg), ar = rect(area), br = rect(bgEl), kr = rect(block);
                if (!(fr.w > 0 && fr.h > 0 && ar.w > 0 && ar.h > 0 && kr.w > 0 && kr.h > 0)) return null;
                const fgs = gs(fg);
                const size = (fgs.backgroundSize || '').split(/\\s+/).map(parseFloat);
                const pos = [parseFloat(fgs.backgroundPositionX), parseFloat(fgs.backgroundPositionY)];
                if (!isFinite(pos[0])) pos[0] = 0;
                if (!isFinite(pos[1])) pos[1] = 0;
                return {bgUrl: ex(gs(bgEl).backgroundImage), spriteUrl: ex(fgs.backgroundImage),
                        fg: fr, area: ar, bg: br, block: kr, bgSize: size, bgPos: pos};
            }""")
        except BrowserError:
            data = None
        if (data and data.get('bgUrl') and data.get('spriteUrl')
                and data['bgUrl'] != previous_bg):
            return data
        page.wait_for_timeout(150)
    return None


def _tencent_fetch(page, url):
    try:
        try:
            response = page.request.get(url, timeout=8000)
        except TypeError:
            response = page.request.get(url)
        return response.body() if response.ok else None
    except BrowserError:
        return None


def _tencent_gap_dx(bg_bytes, sprite_bytes, info):
    """返回 (需要拖动的页面像素 dx, 匹配得分)；失败返回 None。"""
    import numpy as np
    from PIL import Image, ImageFilter

    try:
        bg = np.asarray(Image.open(io.BytesIO(bg_bytes)).convert('RGB')).astype(np.float32)
        sprite = Image.open(io.BytesIO(sprite_bytes)).convert('RGBA')
    except Exception:
        return None
    sw, sh = sprite.size
    cx, cy, cw, ch = 140, 490, 120, 120  # 腾讯 TCaptcha 精灵图固定布局，CSS 推导失败时回退
    try:
        size = info.get('bgSize') or []
        pos = info.get('bgPos') or [0, 0]
        if len(size) >= 1 and size[0] > 0 and sw > 0:
            ss = size[0] / sw
            px = -pos[0] / ss
            py = -pos[1] / ss
            w = info['fg']['w'] / ss
            h = info['fg']['h'] / ss
            if 0 <= px <= sw - w + 1 and 0 <= py <= sh - h + 1 and w >= 20 and h >= 20:
                cx, cy, cw, ch = int(round(px)), int(round(py)), int(round(w)), int(round(h))
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        pass
    if cx < 0 or cy < 0 or cx + cw > sw or cy + ch > sh:
        cx, cy, cw, ch = 140, 490, 120, 120
    piece = np.asarray(sprite.crop((cx, cy, cx + cw, cy + ch))).astype(np.float32)
    alpha = piece[..., 3]
    shape = alpha > 120
    if shape.sum() < 200:
        shape = alpha > 60
    if shape.sum() < 100:
        return None

    def erode(mask, k):
        im = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(k))
        return np.asarray(im) > 127

    ring = shape & ~erode(shape, 7)
    if ring.sum() < 50:
        ring = shape & ~erode(shape, 5)
    if ring.sum() < 20:
        return None
    kernel = ring.astype(np.float32)
    kh, kw = ring.shape
    H, W = bg.shape[:2]
    if H < kh or W < kw:
        return None
    gray = 0.299 * bg[..., 0] + 0.587 * bg[..., 1] + 0.114 * bg[..., 2]
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = np.clip((gx + gy) / 50.0, 0.0, 1.0)
    fa = np.fft.rfft2(grad, s=(H + kh, W + kw))
    fk = np.fft.rfft2(kernel[::-1, ::-1], s=(H + kh, W + kw))
    corr = np.fft.irfft2(fa * fk, s=(H + kh, W + kw))[kh - 1:H, kw - 1:W] / float(kernel.sum())
    try:
        scale = info['bg']['w'] / float(W)
        init_x = (info['fg']['x'] - info['area']['x']) / scale
        init_y = (info['fg']['y'] - info['area']['y']) / scale
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    if scale <= 0:
        return None
    ty = int(round(init_y))
    if not (0 <= ty < corr.shape[0]):
        return None
    x_lo = max(0, int(round(init_x)))
    x_hi = min(corr.shape[1] - 1, W - kw)
    if x_hi <= x_lo:
        return None
    row = corr[ty, x_lo:x_hi + 1]
    best_idx = int(row.argmax())
    score = float(row[best_idx])
    if score < 0.30:
        return None
    tx = x_lo + best_idx
    dx_css = (tx - init_x) * scale
    return dx_css, score


def _tencent_drag(page, block, dx_css, *, steps=20, step_ms=15):
    sx = block['x'] + block['w'] / 2.0
    sy = block['y'] + block['h'] / 2.0
    moved = False
    try:
        try:
            page.mouse.move(sx, sy)
            page.mouse.down()
            moved = True
            for i in range(1, steps + 1):
                page.mouse.move(sx + dx_css * i / steps, sy, steps=2)
                page.wait_for_timeout(step_ms)
            page.wait_for_timeout(120)
            with page.expect_response(lambda r: 'cap_union_new_verify' in r.url, timeout=10000) as info:
                page.mouse.up()
            moved = False
            body = info.value.json()
        except BrowserTimeout:
            return False
        except BrowserError:
            return False
        if not isinstance(body, dict):
            return False
        return str(body.get('errorCode')) == '0' and bool(body.get('ticket'))
    except (BrowserError, ValueError):
        return False
    finally:
        if moved:
            try:
                page.mouse.up()
            except BrowserError:
                pass


def solve_tencent(page, *, attempts=ATTEMPTS, load_timeout_ms=LOAD_TIMEOUT_MS,
                  nav_timeout_ms=NAV_TIMEOUT_MS):
    """若页面出现腾讯 TCaptcha 滑块弹层，识别缺口并拖动滑块；校验成功返回 True。"""
    if not is_tencent_captcha(page):
        return False
    previous_bg = None
    for attempt in range(attempts):
        challenge = _tencent_challenge(page, previous_bg=previous_bg, timeout_ms=load_timeout_ms)
        if not challenge:
            return False
        previous_bg = challenge['bgUrl']
        bg_bytes = _tencent_fetch(page, challenge['bgUrl'])
        sprite_bytes = _tencent_fetch(page, challenge['spriteUrl'])
        if not bg_bytes or not sprite_bytes:
            logging.getLogger(__name__).warning('知网腾讯滑块验证图片读取失败，转人工处理')
            return False
        solved = _tencent_gap_dx(bg_bytes, sprite_bytes, challenge)
        if not solved:
            logging.getLogger(__name__).warning('知网腾讯滑块验证自动识别未成功，转人工处理')
            return False
        dx_css, score = solved
        page.wait_for_timeout(300)
        if _tencent_drag(page, challenge['block'], dx_css):
            deadline = time.monotonic() + min(3.0, nav_timeout_ms / 1000)
            while time.monotonic() < deadline:
                if not is_tencent_captcha(page):
                    break
                page.wait_for_timeout(120)
            logging.getLogger(__name__).info('知网腾讯滑块验证自动识别通过')
            return True
        if attempt + 1 < attempts:
            page.wait_for_timeout(500)
    logging.getLogger(__name__).warning('知网腾讯滑块验证自动识别未通过，转人工处理')
    return False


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
