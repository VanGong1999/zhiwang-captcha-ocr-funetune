"""腾讯 TCaptcha 滑块（登录页/首页弹层）与真实 blockPuzzle 样本的自动求解测试。"""
import io
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

from rag import cnki_captcha

_REPO_ROOT = Path(__file__).resolve().parents[2]
BLOCK_DATASET = Path(os.environ.get('CNKI_BLOCKPUZZLE_DIR',
                                    _REPO_ROOT / 'collector' / 'data' / 'blockpuzzle'))


def _tencent_fixtures(target_x=350, target_y=120):
    """合成精灵图与底图：拼图轮廓环在底图目标位置有高频梯度边缘。"""
    import numpy as np
    sprite = Image.new('RGBA', (682, 620), (0, 0, 0, 0))
    ImageDraw.Draw(sprite).rectangle([160, 500, 240, 600], fill=(210, 70, 70, 255))
    sbuf = io.BytesIO(); sprite.save(sbuf, format='PNG')
    bg = np.full((390, 672, 3), 90, dtype=np.uint8)
    yy, xx = np.mgrid[0:100, 0:80]
    bg[target_y + 10:target_y + 110, target_x + 20:target_x + 100] = (((yy + xx) % 2) * 255).astype(np.uint8)[..., None]
    bbuf = io.BytesIO(); Image.fromarray(bg).save(bbuf, format='PNG')
    return bbuf.getvalue(), sbuf.getvalue()


def _tencent_html(sprite_url, bg_url, init_x=50, init_y=120, scale=330.0 / 672.0):
    fg_w = 120 * scale
    fg_h = 120 * scale
    return f"""<!doctype html><meta charset=utf-8><title>安全验证</title>
<style>body{{margin:0}} .tencent-captcha-dy__image-area{{position:absolute;left:475px;top:268px;width:330px;height:191.5px}}
.tencent-captcha-dy__verify-bg-img{{position:absolute;left:0;top:0;width:330px;height:191.5px;
  background-image:url("{bg_url}");background-size:100% auto}}
.tencent-captcha-dy__fg-item{{position:absolute;width:{fg_w}px;height:{fg_h}px;
  left:{init_x * scale}px;top:{init_y * scale}px;background-image:url("{sprite_url}");
  background-size:{682 * scale}px {620 * scale}px;background-position:{-140 * scale}px {-490 * scale}px}}
.tencent-captcha-dy__slider-block{{position:absolute;left:498px;top:482px;width:60px;height:47px;background:#08f}}
</style>
<div class="tencent-captcha-dy__verify-bg-img"></div>
<div class="tencent-captcha-dy__image-area"><div class="tencent-captcha-dy__fg-item"></div></div>
<div class="tencent-captcha-dy__slider-block"></div>
<script>
const block = document.querySelector('.tencent-captcha-dy__slider-block');
let dragging = false, startX = 0, startLeft = 0;
window.__dxs = [];
block.addEventListener('mousedown', e => {{
  dragging = true; startX = e.clientX; startLeft = parseFloat(block.style.left || '498'); e.preventDefault();
}});
document.addEventListener('mousemove', e => {{
  if (dragging) block.style.left = (startLeft + e.clientX - startX) + 'px';
}});
document.addEventListener('mouseup', e => {{
  if (!dragging) return;
  dragging = false;
  const dx = parseFloat(block.style.left || '498') - startLeft;
  window.__dxs.push(dx);
  fetch('https://turing.captcha.qcloud.com/cap_union_new_verify', {{
    method: 'POST', headers: {{'Content-Type': 'application/json'}}, body: JSON.stringify({{dx}})
  }});
}});
</script>"""


class TencentMatcherTests(unittest.TestCase):
    def test_gap_matching_finds_synthetic_target(self):
        bg_bytes, sprite_bytes = _tencent_fixtures(target_x=350, target_y=120)
        scale = 330.0 / 672.0
        info = {
            'fg': {'x': 475 + 50 * scale, 'y': 268 + 120 * scale, 'w': 120 * scale, 'h': 120 * scale},
            'area': {'x': 475, 'y': 268, 'w': 330, 'h': 191.5},
            'bg': {'x': 475, 'y': 268, 'w': 330, 'h': 191.5},
            'bgSize': [682 * scale, 620 * scale], 'bgPos': [-140 * scale, -490 * scale],
        }
        result = cnki_captcha._tencent_gap_dx(bg_bytes, sprite_bytes, info)
        self.assertIsNotNone(result)
        dx_css, score = result
        self.assertAlmostEqual(dx_css, (350 - 50) * scale, delta=5)
        self.assertGreater(score, 0.3)

    def test_missing_captcha_dom_is_not_tencent(self):
        with sync_playwright() as engine:
            browser = engine.chromium.launch(channel='chromium', chromium_sandbox=True)
            try:
                page = browser.new_page()
                page.set_content('<div class="tencent-captcha-dy__header-text">拖动下方滑块完成拼图</div>')
                self.assertFalse(cnki_captcha.is_tencent_captcha(page))
            finally:
                browser.close()


class TencentSolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine = sync_playwright().start()
        cls.addClassCleanup(engine.stop)
        cls.browser = engine.chromium.launch(channel='chromium', chromium_sandbox=True)
        cls.addClassCleanup(cls.browser.close)

    def open_page(self, *, accept_dx=147.3):
        bg_bytes, sprite_bytes = _tencent_fixtures()
        html = _tencent_html('https://turing.captcha.qcloud.com/mock_sprite.png',
                             'https://turing.captcha.qcloud.com/mock_bg.png')
        state = {'dxs': [], 'verify': 0}

        def serve(route):
            url = route.request.url
            if 'login.cnki.net' in url and '/verify' not in url:
                route.fulfill(content_type='text/html; charset=utf-8', body=html)
            elif 'cap_union_new_verify' in url:
                data = json.loads(route.request.post_data or '{}')
                state['dxs'].append(data.get('dx'))
                state['verify'] += 1
                ok = abs(float(data.get('dx', -999)) - accept_dx) <= 6
                route.fulfill(content_type='application/json', body=json.dumps(
                    {'errorCode': '0' if ok else '1', 'ticket': 'MOCK_TICKET' if ok else ''}))
            elif 'mock_bg.png' in url:
                route.fulfill(status=200, content_type='image/png', body=bg_bytes)
            elif 'mock_sprite.png' in url:
                route.fulfill(status=200, content_type='image/png', body=sprite_bytes)
            else:
                route.abort()

        ctx = self.browser.new_context(locale='zh-CN', viewport={'width': 1280, 'height': 800})
        self.addCleanup(ctx.close)
        ctx.route('**/*', serve)
        page = ctx.new_page()
        page.goto('https://login.cnki.net/', wait_until='domcontentloaded')
        page.wait_for_selector('.tencent-captcha-dy__fg-item')
        return page, state

    def test_solve_tencent_drags_to_gap_and_parses_verify(self):
        page, state = self.open_page()
        with patch('rag.cnki_captcha._tencent_fetch', side_effect=lambda page, url: (
                _tencent_fixtures()[0] if 'mock_bg' in url else _tencent_fixtures()[1])):
            with patch('rag.cnki_captcha.is_tencent_captcha', return_value=True):
                ok = cnki_captcha.solve_tencent(page)
        self.assertTrue(ok)
        self.assertEqual(state['verify'], 1)
        self.assertLessEqual(abs(state['dxs'][0] - (350 - 50) * 330.0 / 672.0), 6)

    def test_solve_tencent_returns_false_when_verify_rejects(self):
        page, state = self.open_page(accept_dx=-999)
        with patch('rag.cnki_captcha._tencent_fetch', side_effect=lambda page, url: (
                _tencent_fixtures()[0] if 'mock_bg' in url else _tencent_fixtures()[1])):
            with patch('rag.cnki_captcha.is_tencent_captcha', return_value=True):
                ok = cnki_captcha.solve_tencent(page, attempts=1)
        self.assertFalse(ok)
        self.assertEqual(state['verify'], 1)

    def test_solve_verification_dispatches_tencent(self):
        page, _ = self.open_page()
        with patch('rag.cnki_captcha.solve_tencent', return_value=True) as solve:
            self.assertTrue(cnki_captcha.solve_verification(page))
        solve.assert_called_once_with(page)


class LoginWaitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine = sync_playwright().start()
        cls.addClassCleanup(engine.stop)
        cls.browser = engine.chromium.launch(channel='chromium', chromium_sandbox=True)
        cls.addClassCleanup(cls.browser.close)

    def test_login_wait_solves_verification_then_sees_member(self):
        from rag import cnki
        ctx = self.browser.new_context(locale='zh-CN')
        self.addCleanup(ctx.close)
        page = ctx.new_page()
        page.set_content('<div id="headerBox"><span class="ecp_header_personal_loginbg">Guest</span></div>')
        calls = []

        def fake_solve(p):
            calls.append(1)
            p.evaluate("() => { document.getElementById('headerBox').innerHTML = "
                       "'<span class=\"ecp_header_personalName\">Member</span>'; }")
            return True

        with patch('rag.cnki.verification_required', return_value=True), \
             patch('rag.cnki_captcha.solve_verification', side_effect=fake_solve):
            self.assertTrue(cnki._wait_for_login_state(page, 2000))
        self.assertEqual(calls, [1])


class RealBlockPuzzleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine = sync_playwright().start()
        cls.addClassCleanup(engine.stop)
        cls.browser = engine.chromium.launch(channel='chromium', chromium_sandbox=True)
        cls.addClassCleanup(cls.browser.close)

    @classmethod
    def tearDownClass(cls):
        pass

    def test_existing_blockpuzzle_solver_solves_real_collected_sample(self):
        if not BLOCK_DATASET.exists():
            raise unittest.SkipTest('缺少 blockPuzzle 采集数据')
        sample = next((BLOCK_DATASET / '2026-12-20').glob('*/bg.png'))
        bg_bytes = (sample.parent / 'bg.png').read_bytes()
        piece_bytes = (sample.parent / 'piece.png').read_bytes()
        import numpy as np
        bg = np.asarray(Image.open(io.BytesIO(bg_bytes)).convert('RGB')).astype(np.float32)
        pc = np.asarray(Image.open(io.BytesIO(piece_bytes)).convert('RGBA')).astype(np.float32)
        gray = lambda a: 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
        ys, xs = np.where(pc[..., 3] > 20)
        vals = gray(pc[..., :3])[ys, xs]
        vd = vals - vals.mean(); vnorm = np.sqrt((vd * vd).sum())
        scores = []
        for L in range(0, bg.shape[1] - pc.shape[1] + 1):
            bvals = gray(bg)[ys, L + xs]
            bm = bvals - bvals.mean(); denom = vnorm * np.sqrt((bm * bm).sum())
            scores.append(float((vd * bm).sum() / denom) if denom > 1e-6 else -1.0)
        expected = int(np.argmax(scores))
        self.assertGreater(scores[expected], 0.5)
        html = f"""<!doctype html><meta charset=utf-8><title>安全验证</title>
<style>body{{margin:0}} #wrap{{position:relative;width:310px;height:155px;margin:10px}}
#bg,#piece{{position:absolute;left:0;top:0}} #bg{{width:310px;height:155px}} #piece{{width:47px;height:155px}}
#block{{position:absolute;left:0;top:0;width:40px;height:40px;background:#3b82f6}}</style>
<div id=wrap><img id=bg src="data:image/png;base64,{__import__('base64').b64encode(bg_bytes).decode()}">
<img id=piece src="data:image/png;base64,{__import__('base64').b64encode(piece_bytes).decode()}"></div>
<div class="verify-bar-area" style="position:relative;width:312px;height:42px;margin:10px">
<div id=block class="verify-move-block"></div></div>
<script>
const block=document.getElementById('block'); let down=false,sx=0,left=0;
block.addEventListener('mousedown',e=>{{down=true;sx=e.clientX;left=block.getBoundingClientRect().x-e.currentTarget.parentElement.getBoundingClientRect().x;e.preventDefault()}});
document.addEventListener('mousemove',e=>{{if(down)block.style.left=(left+e.clientX-sx)+'px'}});
document.addEventListener('mouseup',e=>{{if(!down)return;down=false;
  const dx=parseFloat(block.style.left||'0');
  fetch('https://kns.cnki.net/verify-api/web/check',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{dx}})}})
  .then(r=>r.json()).then(res=>{{if(res.data&&res.data.result){{setTimeout(()=>{{window.location.href='https://kns.cnki.net/kcms2/article/abstract?v=ok'}},150)}}}});
}});
</script>"""
        state = {'dxs': []}

        def serve(route):
            url = route.request.url
            if '/verify/home' in url:
                route.fulfill(content_type='text/html; charset=utf-8', body=html)
            elif '/verify-api/web/check' in url:
                data = json.loads(route.request.post_data or '{}')
                state['dxs'].append(data.get('dx'))
                ok = abs(float(data.get('dx', -999)) - expected) <= 3
                route.fulfill(content_type='application/json', body=json.dumps(
                    {'code': '0', 'success': True, 'data': {'result': ok}}))
            elif '/kcms2/article/abstract' in url:
                route.fulfill(content_type='text/html', body='<h1>detail</h1>')
            else:
                route.abort()

        ctx = self.browser.new_context(locale='zh-CN')
        self.addCleanup(ctx.close)
        ctx.route('**/*', serve)
        page = ctx.new_page()
        page.goto('https://kns.cnki.net/verify/home?captchaType=blockPuzzle&ident=x&captchaId=c1&returnUrl=',
                  wait_until='domcontentloaded')
        page.wait_for_function("() => { const i=document.getElementById('piece'); return i && i.complete && i.naturalWidth===47 }")
        self.assertTrue(cnki_captcha.solve_blockpuzzle(page))
        self.assertIn('/kcms2/article/abstract', page.url)
        self.assertEqual(len(state['dxs']), 1)
        self.assertLessEqual(abs(state['dxs'][0] - expected), 3)


if __name__ == '__main__':
    unittest.main()
