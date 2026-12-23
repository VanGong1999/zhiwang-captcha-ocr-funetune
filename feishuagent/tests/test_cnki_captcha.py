"""知网点选文字验证码的自动求解。真实 Chromium + 本地页面，不调用外部模型。"""
import json
import unittest
from unittest.mock import patch

from playwright.sync_api import sync_playwright

from rag import cnki
from rag import cnki_captcha
from rag.paper_catalog import CnkiCatalog


VERIFY_HTML = """<!doctype html><meta charset=utf-8><title>安全验证</title>
<div class="verifybox"><div class="verifybox-top">请完成安全验证</div>
<div class="verify-img-panel" style="width:310px;height:155px">
  <img id="pic" style="width:310px;height:155px">
</div>
<div id="prompt">请依次单击【甲,乙,丙 】</div></div>
<script>
const c = document.createElement('canvas'); c.width = 310; c.height = 155;
const x = c.getContext('2d'); x.fillStyle = '#fff'; x.fillRect(0, 0, 310, 155);
document.getElementById('pic').src = c.toDataURL('image/png');
let clicks = [], attempt = 0;
const answers = [[[40, 30], [120, 60], [230, 100]], [[50, 40], [130, 70], [200, 110]]];
document.addEventListener('click', e => {
  if (!e.target.closest('.verify-img-panel')) return;
  const r = document.getElementById('pic').getBoundingClientRect();
  clicks.push([Math.round(e.clientX - r.left), Math.round(e.clientY - r.top)]);
  if (clicks.length !== 3) return;
  const target = answers[attempt];
  const ok = clicks.every((q, i) => Math.hypot(q[0] - target[i][0], q[1] - target[i][1]) <= 8);
  if (ok) {
    window.location.href = 'https://kns.cnki.net/kcms2/article/abstract?v=ok';
    return;
  }
  attempt++;
  clicks = [];
  document.getElementById('prompt').textContent = '请依次单击【丁,戊,己 】';
  const c2 = document.createElement('canvas'); c2.width = 310; c2.height = 155;
  const x2 = c2.getContext('2d'); x2.fillStyle = '#eee'; x2.fillRect(0, 0, 310, 155);
  document.getElementById('pic').src = c2.toDataURL('image/png');
});
</script>"""

DETAIL_HTML = '<h1>论文详情</h1><input id=param-filename value=J1>'
VERIFY_URL = 'https://kns.cnki.net/verify/home?captchaType=clickWord&ident=x&captchaId=c1&returnUrl='


def serve(route):
    url = route.request.url
    if '/verify/home' in url:
        route.fulfill(content_type='text/html; charset=utf-8', body=VERIFY_HTML)
    elif '/kcms2/article/abstract' in url:
        route.fulfill(content_type='text/html; charset=utf-8', body=DETAIL_HTML)
    else:
        route.abort()


class ClickWordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine = sync_playwright().start()
        cls.addClassCleanup(engine.stop)
        cls.browser = engine.chromium.launch(channel='chromium', chromium_sandbox=True)
        cls.addClassCleanup(cls.browser.close)

    def open_page(self, url=VERIFY_URL):
        ctx = self.browser.new_context(locale='zh-CN')
        self.addCleanup(ctx.close)
        ctx.route('**/*', serve)
        page = ctx.new_page()
        page.goto(url, wait_until='domcontentloaded')
        page.wait_for_function(
            "() => { const i = document.getElementById('pic'); return i && i.complete && i.naturalWidth === 310 }"
        )
        return page

    def test_solves_clickword_and_redirects_to_return_url(self):
        page = self.open_page()
        seen = {}

        def recognize(challenge):
            seen['words'] = challenge['words']
            seen['size'] = (challenge['width'], challenge['height'])
            seen['image_head'] = challenge['scaled_image'][:8]
            return [(40, 30), (120, 60), (230, 100)]

        self.assertTrue(cnki_captcha.solve_clickword(page, recognize=recognize))
        self.assertIn('/kcms2/article/abstract', page.url)
        self.assertEqual(seen['words'], ['甲', '乙', '丙'])
        self.assertEqual(seen['size'], (310, 155))
        self.assertEqual(seen['image_head'], b'\x89PNG\r\n\x1a\n')

    def test_retries_after_wrong_clicks_with_refreshed_challenge(self):
        page = self.open_page()
        calls = []

        def recognize(challenge):
            calls.append(list(challenge['words']))
            if len(calls) == 1:
                return [(10, 10), (20, 20), (30, 30)]
            return [(50, 40), (130, 70), (200, 110)]

        self.assertTrue(cnki_captcha.solve_clickword(page, recognize=recognize))
        self.assertEqual(calls, [['甲', '乙', '丙'], ['丁', '戊', '己']])
        self.assertIn('/kcms2/article/abstract', page.url)

    def test_failed_recognition_leaves_page_for_human(self):
        page = self.open_page()
        self.assertFalse(cnki_captcha.solve_clickword(page, recognize=lambda c: None))
        self.assertIn('/verify/home', page.url)

    def test_non_clickword_verification_is_not_attempted(self):
        ctx = self.browser.new_context(locale='zh-CN')
        self.addCleanup(ctx.close)
        ctx.route('**/*', lambda r: r.fulfill(content_type='text/html; charset=utf-8', body='<title>安全验证</title>'))
        page = ctx.new_page()
        page.goto('https://kns.cnki.net/verify/home?captchaType=blockPuzzle&ident=x&captchaId=c1&returnUrl=')
        called = []
        self.assertFalse(cnki_captcha.solve_clickword(page, recognize=lambda c: called.append(1)))
        self.assertEqual(called, [])

    def test_catalog_wait_for_human_uses_solver_without_notifying(self):
        page = self.open_page()
        notifications = []
        catalog = CnkiCatalog(page, lambda n: notifications.append(n), timeout_ms=500)
        with patch('rag.cnki_captcha.recognize_clickword', return_value=[(40, 30), (120, 60), (230, 100)]):
            self.assertEqual(catalog.wait_for_human(1), '')
        self.assertEqual(notifications, [])
        self.assertIn('/kcms2/article/abstract', page.url)

    def test_catalog_wait_for_human_falls_back_to_operator(self):
        page = self.open_page()
        notifications = []

        def notify(number):
            notifications.append(number)
            page.goto('https://kns.cnki.net/kcms2/article/abstract?v=manual', wait_until='domcontentloaded')

        catalog = CnkiCatalog(page, notify, timeout_ms=500)
        with patch('rag.cnki_captcha.recognize_clickword', return_value=None):
            self.assertEqual(catalog.wait_for_human(1), '')
        self.assertEqual(notifications, [1])
        self.assertIn('/kcms2/article/abstract', page.url)

    def test_reader_wait_for_page_solves_before_raising(self):
        page = self.open_page()
        with patch('rag.cnki_captcha.recognize_clickword', return_value=[(40, 30), (120, 60), (230, 100)]):
            cnki._wait_for_page(page, 'h1', 'detail')
        self.assertEqual(page.locator('h1').inner_text(), '论文详情')

    def test_reader_wait_for_page_still_raises_when_solver_fails(self):
        page = self.open_page()
        with patch('rag.cnki_captcha.recognize_clickword', return_value=None):
            with self.assertRaises(cnki.CitationError) as caught:
                cnki._wait_for_page(page, 'h1', 'detail')
        self.assertEqual((caught.exception.result['stage'], caught.exception.result['field']), ('detail', 'verification'))

BLOCKPUZZLE_HTML = """<!doctype html><meta charset=utf-8><title>安全验证</title>
<style>
  body { margin: 0; }
  #wrap { position: relative; width: 310px; height: 155px; margin: 10px; }
  #bg, #piece { position: absolute; left: 0; top: 0; }
  #bg { width: 310px; height: 155px; }
  #piece { width: 47px; height: 155px; }
  #bar { position: relative; width: 312px; height: 42px; background: #eee; margin: 10px; }
  #block { position: absolute; left: 0; top: 0; width: 40px; height: 40px; background: #3b82f6; }
</style>
<div id="wrap"><img id="bg"><img id="piece"></div>
<div id="bar" class="verify-bar-area"><div id="block" class="verify-move-block"></div></div>
<script>
const bgImg = document.getElementById('bg');
const pieceImg = document.getElementById('piece');
const block = document.getElementById('block');
const W = 310, H = 155, PW = 47, PH = 155;
const targets = [120, 190];
let scenario = 0, dragging = false, startX = 0, dxNow = 0;
function makeChallenge(target) {
  window.__target = target;
  const bg = document.createElement('canvas'); bg.width = W; bg.height = H;
  const bx = bg.getContext('2d');
  const id = bx.createImageData(W, H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 4;
      const v = (x * 37 + y * 91 + ((x * y) >> 3) + scenario * 17) % 251;
      id.data[i] = v;
      id.data[i + 1] = (v * 3 + x + scenario * 5) % 256;
      id.data[i + 2] = (v * 7 + y) % 256;
      id.data[i + 3] = 255;
    }
  }
  bx.putImageData(id, 0, 0);
  const pc = document.createElement('canvas'); pc.width = PW; pc.height = PH;
  const px = pc.getContext('2d');
  const pid = px.createImageData(PW, PH);
  const px0 = 5, py0 = 60, pw = 26, ph = 30;
  for (let y = 0; y < ph; y++) {
    for (let x = 0; x < pw; x++) {
      const si = ((py0 + y) * W + (target + px0 + x)) * 4;
      const di = ((py0 + y) * PW + (px0 + x)) * 4;
      for (let k = 0; k < 4; k++) pid.data[di + k] = id.data[si + k];
    }
  }
  px.putImageData(pid, 0, 0);
  bgImg.src = bg.toDataURL('image/png');
  pieceImg.src = pc.toDataURL('image/png');
  block.style.left = '0px';
  pieceImg.style.left = '0px';
  dxNow = 0;
}
makeChallenge(targets[0]);
block.addEventListener('mousedown', (e) => { dragging = true; startX = e.clientX; e.preventDefault(); });
document.addEventListener('mousemove', (e) => {
  if (!dragging) return;
  dxNow = Math.max(0, Math.round(e.clientX - startX));
  block.style.left = dxNow + 'px';
  pieceImg.style.left = dxNow + 'px';
});
document.addEventListener('mouseup', () => {
  if (!dragging) return;
  dragging = false;
  fetch('https://kns.cnki.net/verify-api/web/check', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({dx: dxNow})
  }).then((r) => r.json()).then((res) => {
    if (res.data && res.data.result) {
      setTimeout(() => { window.location.href = 'https://kns.cnki.net/kcms2/article/abstract?v=ok'; }, 200);
    } else {
      scenario = 1;
      makeChallenge(targets[1]);
    }
  });
});
</script>"""

BLOCKPUZZLE_URL = 'https://kns.cnki.net/verify/home?captchaType=blockPuzzle&ident=x&captchaId=c1&returnUrl='


class BlockPuzzleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine = sync_playwright().start()
        cls.addClassCleanup(engine.stop)
        cls.browser = engine.chromium.launch(channel='chromium', chromium_sandbox=True)
        cls.addClassCleanup(cls.browser.close)

    def open_page(self, *, target=120, fail_first=False, always_fail=False):
        state = {'checks': 0, 'dxs': []}

        def serve(route):
            url = route.request.url
            if '/verify/home' in url:
                route.fulfill(content_type='text/html; charset=utf-8', body=BLOCKPUZZLE_HTML)
            elif '/verify-api/web/check' in url:
                try:
                    data = json.loads(route.request.post_data or '{}')
                except ValueError:
                    data = {}
                dx = data.get('dx', -999)
                state['checks'] += 1
                state['dxs'].append(dx)
                if always_fail:
                    ok = False
                elif fail_first and state['checks'] == 1:
                    ok = False
                else:
                    expected = 190 if fail_first else target
                    ok = abs(dx - expected) <= 3
                route.fulfill(content_type='application/json',
                              body=json.dumps({'code': '0', 'success': True, 'data': {'result': ok}}))
            elif '/kcms2/article/abstract' in url:
                route.fulfill(content_type='text/html; charset=utf-8', body=DETAIL_HTML)
            else:
                route.abort()

        ctx = self.browser.new_context(locale='zh-CN')
        self.addCleanup(ctx.close)
        ctx.route('**/*', serve)
        page = ctx.new_page()
        page.goto(BLOCKPUZZLE_URL, wait_until='domcontentloaded')
        page.wait_for_function(
            "() => { const i = document.getElementById('bg'); return i && i.complete && i.naturalWidth === 310 }"
        )
        return page, state

    def test_solves_blockpuzzle_and_redirects(self):
        page, state = self.open_page(target=120)
        self.assertTrue(cnki_captcha.solve_blockpuzzle(page))
        self.assertIn('/kcms2/article/abstract', page.url)
        self.assertEqual(state['checks'], 1)
        self.assertLessEqual(abs(state['dxs'][0] - 120), 3)

    def test_blockpuzzle_retries_after_failed_check(self):
        page, state = self.open_page(fail_first=True)
        self.assertTrue(cnki_captcha.solve_blockpuzzle(page))
        self.assertEqual(state['checks'], 2)
        self.assertLessEqual(abs(state['dxs'][1] - 190), 3)
        self.assertIn('/kcms2/article/abstract', page.url)

    def test_blockpuzzle_returns_false_after_two_failures(self):
        page, state = self.open_page(always_fail=True)
        self.assertFalse(cnki_captcha.solve_blockpuzzle(page))
        self.assertEqual(state['checks'], 2)
        self.assertIn('/verify/home', page.url)

    def test_solve_verification_dispatches_blockpuzzle(self):
        page, state = self.open_page(target=120)
        with patch('rag.cnki_captcha.recognize_clickword') as recognize:
            self.assertTrue(cnki_captcha.solve_verification(page))
            recognize.assert_not_called()
        self.assertIn('/kcms2/article/abstract', page.url)

    def test_catalog_wait_for_human_solves_blockpuzzle(self):
        page, state = self.open_page(target=120)
        notifications = []
        catalog = CnkiCatalog(page, lambda n: notifications.append(n), timeout_ms=500)
        self.assertEqual(catalog.wait_for_human(1), '')
        self.assertEqual(notifications, [])
        self.assertIn('/kcms2/article/abstract', page.url)

    def test_reader_wait_for_page_solves_blockpuzzle(self):
        page, state = self.open_page(target=120)
        cnki._wait_for_page(page, 'h1', 'detail')
        self.assertEqual(page.locator('h1').inner_text(), '论文详情')

CHARWORD_HTML = """<!doctype html><meta charset=utf-8><title>安全验证</title>
<div class="verify-img-panel" style="width:120px;height:40px"><img id="pic" style="width:120px;height:40px"></div>
<input class="verify-input" placeholder="请输入验证码">
<div class="verify-btn">确定</div>
<script>
let round = 0;
function make(n) {
  const c = document.createElement('canvas'); c.width = 120; c.height = 40;
  const x = c.getContext('2d');
  x.fillStyle = 'rgb(' + (180 + n) + ',220,255)'; x.fillRect(0, 0, 120, 40);
  document.getElementById('pic').src = c.toDataURL('image/png');
}
make(0);
document.querySelector('.verify-btn').addEventListener('click', () => {
  const text = document.querySelector('.verify-input').value;
  fetch('https://kns.cnki.net/verify-api/web/check', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({text})
  }).then((r) => r.json()).then((res) => {
    if (res.data && res.data.result) {
      setTimeout(() => { window.location.href = 'https://kns.cnki.net/kcms2/article/abstract?v=ok'; }, 150);
    } else {
      make(++round);
      document.querySelector('.verify-input').value = '';
    }
  });
});
</script>"""

CHARWORD_URL = 'https://kns.cnki.net/verify/home?captchaType=charWord&ident=x&captchaId=c1&returnUrl='


class CharWordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine = sync_playwright().start()
        cls.addClassCleanup(engine.stop)
        cls.browser = engine.chromium.launch(channel='chromium', chromium_sandbox=True)
        cls.addClassCleanup(cls.browser.close)

    def open_page(self, *, expected='5915', fail_first=False, always_fail=False):
        state = {'checks': 0, 'texts': []}

        def serve(route):
            url = route.request.url
            if '/verify/home' in url:
                route.fulfill(content_type='text/html; charset=utf-8', body=CHARWORD_HTML)
            elif '/verify-api/web/check' in url:
                try:
                    data = json.loads(route.request.post_data or '{}')
                except ValueError:
                    data = {}
                text = data.get('text', '')
                state['checks'] += 1
                state['texts'].append(text)
                if always_fail:
                    ok = False
                elif fail_first and state['checks'] == 1:
                    ok = False
                else:
                    ok = text == ('7326' if fail_first else expected)
                route.fulfill(content_type='application/json',
                              body=json.dumps({'code': '0', 'success': True, 'data': {'result': ok}}))
            elif '/kcms2/article/abstract' in url:
                route.fulfill(content_type='text/html; charset=utf-8', body=DETAIL_HTML)
            else:
                route.abort()

        ctx = self.browser.new_context(locale='zh-CN')
        self.addCleanup(ctx.close)
        ctx.route('**/*', serve)
        page = ctx.new_page()
        page.goto(CHARWORD_URL, wait_until='domcontentloaded')
        page.wait_for_function(
            "() => { const i = document.getElementById('pic'); return i && i.complete && i.naturalWidth === 120 }"
        )
        return page, state

    def test_solves_charword_and_redirects(self):
        page, state = self.open_page(expected='5915')
        with patch('rag.cnki_captcha.recognize_charword', return_value='5915'):
            self.assertTrue(cnki_captcha.solve_charword(page))
        self.assertIn('/kcms2/article/abstract', page.url)
        self.assertEqual(state['texts'], ['5915'])

    def test_charword_retries_after_failed_check(self):
        page, state = self.open_page(fail_first=True)
        with patch('rag.cnki_captcha.recognize_charword', side_effect=['5915', '7326']):
            self.assertTrue(cnki_captcha.solve_charword(page))
        self.assertEqual(state['texts'], ['5915', '7326'])
        self.assertIn('/kcms2/article/abstract', page.url)

    def test_charword_returns_false_after_two_failures(self):
        page, state = self.open_page(always_fail=True)
        with patch('rag.cnki_captcha.recognize_charword', return_value='5915'):
            self.assertFalse(cnki_captcha.solve_charword(page))
        self.assertEqual(state['checks'], 2)
        self.assertIn('/verify/home', page.url)

    def test_charword_rejects_invalid_text(self):
        page, state = self.open_page()
        with patch('rag.cnki_captcha.recognize_charword', return_value='12!'):
            self.assertFalse(cnki_captcha.solve_charword(page))
        self.assertEqual(state['checks'], 0)
        self.assertIn('/verify/home', page.url)

    def test_solve_verification_dispatches_charword(self):
        page, state = self.open_page(expected='5915')
        with patch('rag.cnki_captcha.recognize_charword', return_value='5915'):
            self.assertTrue(cnki_captcha.solve_verification(page))
        self.assertIn('/kcms2/article/abstract', page.url)

    def test_catalog_wait_for_human_solves_charword(self):
        page, state = self.open_page(expected='5915')
        notifications = []
        catalog = CnkiCatalog(page, lambda n: notifications.append(n), timeout_ms=500)
        with patch('rag.cnki_captcha.recognize_charword', return_value='5915'):
            self.assertEqual(catalog.wait_for_human(1), '')
        self.assertEqual(notifications, [])
        self.assertIn('/kcms2/article/abstract', page.url)

    def test_reader_wait_for_page_solves_charword(self):
        page, state = self.open_page(expected='5915')
        with patch('rag.cnki_captcha.recognize_charword', return_value='5915'):
            cnki._wait_for_page(page, 'h1', 'detail')
        self.assertEqual(page.locator('h1').inner_text(), '论文详情')
