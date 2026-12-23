"""本地微调模型接入知网验证码：真实样本推理 + 与 solve_verification 的端到端联调。"""
import base64
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from rag import cnki_captcha
from rag import cnki_local_models

_REPO_ROOT = Path(__file__).resolve().parents[2]
CLICK_DATASET = Path(os.environ.get('CNKI_CLICKWORD_DATASET_DIR',
                                    _REPO_ROOT / 'finetune' / 'clickword-dataset'))
CHAR_DATASET = Path(os.environ.get('CNKI_CHARWORD_DATASET_DIR',
                                   _REPO_ROOT / 'finetune' / 'charword-dataset'))
CLICK_SAMPLE = 'clickword/2026-12-20/000029_3d8c904a'
CLICK_MODELS = Path(cnki_local_models.CLICKWORD_MODEL_DIR)
CHAR_MODELS = Path(cnki_local_models.CHARWORD_MODEL_DIR)


def _need(path):
    if not Path(path).exists():
        raise unittest.SkipTest(f'缺少本地数据或模型：{path}')


def _click_sample():
    _need(CLICK_DATASET / 'finetune' / 'annotations_corrected.jsonl')
    _need(CLICK_DATASET / 'data' / CLICK_SAMPLE / 'image.png')
    _need(CLICK_MODELS / 'onnx' / 'manifest.json')
    rec = next(json.loads(l) for l in (CLICK_DATASET / 'finetune' / 'annotations_corrected.jsonl')
               .read_text().splitlines() if CLICK_SAMPLE in l)
    im = Image.open(CLICK_DATASET / 'data' / CLICK_SAMPLE / 'image.png').convert('RGB')
    return rec, im


def _char_sample():
    _need(CHAR_DATASET / 'annotations' / 'charword.jsonl')
    _need(CHAR_MODELS / 'manifest.json')
    rec = json.loads((CHAR_DATASET / 'annotations' / 'charword.jsonl').read_text().splitlines()[0])
    im = Image.open(CHAR_DATASET / 'data' / rec['id'] / 'image.jpg').convert('RGB')
    return rec, im


def _data_url(im, fmt='PNG'):
    buf = io.BytesIO()
    im.save(buf, format=fmt)
    mime = 'image/jpeg' if fmt == 'JPEG' else 'image/png'
    return f'data:{mime};base64,' + base64.b64encode(buf.getvalue()).decode()


def _inside(point, box):
    x, y = point
    return box['x1'] <= x <= box['x2'] and box['y1'] <= y <= box['y2']


class LocalModelTests(unittest.TestCase):
    def test_clickword_local_real_sample(self):
        rec, im = _click_sample()
        challenge = {'src': _data_url(im, 'PNG'), 'words': rec['words'], 'width': 310, 'height': 155}
        points = cnki_local_models.recognize_clickword(challenge)
        self.assertIsNotNone(points)
        self.assertEqual(len(points), 3)
        for point, box in zip(points, rec['boxes']):
            self.assertTrue(_inside(point, box), (rec['id'], point, box))

    def test_clickword_local_detector_fallback_when_backgrounds_unknown(self):
        rec, im = _click_sample()
        arr = np.asarray(im).astype(np.int16)
        arr = np.clip(arr + 12, 0, 255).astype(np.uint8)  # 破坏与固定底图的逐像素匹配
        challenge = {'src': _data_url(Image.fromarray(arr), 'PNG'), 'words': rec['words'],
                     'width': 310, 'height': 155}
        points = cnki_local_models.recognize_clickword(challenge)
        self.assertIsNotNone(points)
        for point, box in zip(points, rec['boxes']):
            self.assertTrue(_inside(point, box), (rec['id'], point, box))

    def test_charword_local_real_sample(self):
        rec, im = _char_sample()
        challenge = {'src': _data_url(im, 'JPEG'), 'width': 120, 'height': 40}
        self.assertEqual(cnki_local_models.recognize_charword(challenge), rec['text'])

    def test_clickword_falls_back_to_codex_when_local_returns_none(self):
        with patch('rag.cnki_local_models.recognize_clickword', return_value=None), \
             patch('rag.cnki_captcha._recognize_clickword_codex', return_value=[(1, 2), (3, 4), (5, 6)]) as codex:
            result = cnki_captcha.recognize_clickword({'words': ['甲', '乙', '丙'], 'width': 310, 'height': 155})
        self.assertEqual(result, [(1, 2), (3, 4), (5, 6)])
        codex.assert_called_once()

    def test_charword_falls_back_to_codex_when_local_returns_none(self):
        with patch('rag.cnki_local_models.recognize_charword', return_value=None), \
             patch('rag.cnki_captcha._recognize_charword_codex', return_value='5915') as codex:
            result = cnki_captcha.recognize_charword({'width': 120, 'height': 40})
        self.assertEqual(result, '5915')
        codex.assert_called_once()


CLICK_HTML_TEMPLATE = """<!doctype html><meta charset=utf-8><title>安全验证</title>
<div class="verifybox"><div class="verifybox-top">请完成安全验证</div>
<div class="verify-img-panel" style="width:310px;height:155px">
  <img id="pic" src="%(src)s" style="width:310px;height:155px">
</div>
<div id="prompt">请依次单击【%(words)s】</div></div>
<script>
const boxes = %(boxes)s;
let clicks = [];
document.addEventListener('click', e => {
  if (!e.target.closest('.verify-img-panel')) return;
  const r = document.getElementById('pic').getBoundingClientRect();
  clicks.push([e.clientX - r.left, e.clientY - r.top]);
  if (clicks.length !== 3) return;
  const ok = clicks.every((q, i) => q[0] >= boxes[i][0] && q[0] <= boxes[i][2]
                                    && q[1] >= boxes[i][1] && q[1] <= boxes[i][3]);
  if (ok) { window.location.href = 'https://kns.cnki.net/kcms2/article/abstract?v=ok'; }
  else { clicks = []; }
});
</script>"""

CHAR_HTML_TEMPLATE = """<!doctype html><meta charset=utf-8><title>安全验证</title>
<div class="verify-img-panel" style="width:120px;height:40px">
  <img id="pic" src="%(src)s" style="width:120px;height:40px"></div>
<input class="verify-input" placeholder="请输入验证码">
<div class="verify-btn">确定</div>
<script>
document.querySelector('.verify-btn').addEventListener('click', () => {
  const text = document.querySelector('.verify-input').value;
  fetch('https://kns.cnki.net/verify-api/web/check', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({text})
  }).then((r) => r.json()).then((res) => {
    if (res.data && res.data.result) {
      setTimeout(() => { window.location.href = 'https://kns.cnki.net/kcms2/article/abstract?v=ok'; }, 150);
    }
  });
});
</script>"""

DETAIL_HTML = '<h1>论文详情</h1>'


class SettingTests(unittest.TestCase):
    def test_runtime_env_used_when_process_env_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / 'runtime.env'
            env_file.write_text('CNKI_CLICKWORD_MODEL_DIR=/srv/models/clickword\n')
            with patch.object(cnki_local_models, 'RUNTIME_ENV', env_file), \
                    patch.dict(os.environ, {}, clear=True):
                self.assertEqual(cnki_local_models._setting('CNKI_CLICKWORD_MODEL_DIR', '/default'),
                                 '/srv/models/clickword')
                self.assertEqual(cnki_local_models._setting('CNKI_CHARWORD_MODEL_DIR', '/default'), '/default')

    def test_process_env_overrides_runtime_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / 'runtime.env'
            env_file.write_text('CNKI_CLICKWORD_MODEL_DIR=/srv/models/clickword\n')
            with patch.object(cnki_local_models, 'RUNTIME_ENV', env_file), \
                    patch.dict(os.environ, {'CNKI_CLICKWORD_MODEL_DIR': '/env/clickword'}, clear=True):
                self.assertEqual(cnki_local_models._setting('CNKI_CLICKWORD_MODEL_DIR', '/default'),
                                 '/env/clickword')

    def test_missing_runtime_env_falls_back_to_default(self):
        with patch.object(cnki_local_models, 'RUNTIME_ENV', Path('/nonexistent/runtime.env')), \
                patch.dict(os.environ, {}, clear=True):
            self.assertEqual(cnki_local_models._setting('CNKI_CHARWORD_MIN_CONF', '0.40'), '0.40')


class LocalSolverIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine = sync_playwright().start()
        cls.addClassCleanup(engine.stop)
        cls.browser = engine.chromium.launch(channel='chromium', chromium_sandbox=True)
        cls.addClassCleanup(cls.browser.close)

    def _open(self, html_path_key, html, checks=None):
        state = {'checks': 0, 'texts': []}

        def serve(route):
            url = route.request.url
            if '/verify/home' in url:
                route.fulfill(content_type='text/html; charset=utf-8', body=html)
            elif '/verify-api/web/check' in url and html_path_key == 'char':
                data = json.loads(route.request.post_data or '{}')
                state['checks'] += 1
                state['texts'].append(data.get('text', ''))
                ok = data.get('text') == checks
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
        url = ('https://kns.cnki.net/verify/home?captchaType=clickWord&ident=x&captchaId=c1&returnUrl='
               if html_path_key == 'click' else
               'https://kns.cnki.net/verify/home?captchaType=charWord&ident=x&captchaId=c1&returnUrl=')
        page.goto(url, wait_until='domcontentloaded')
        page.wait_for_function("() => { const i = document.getElementById('pic'); return i && i.complete && i.naturalWidth > 0 }")
        return page, state

    def test_solve_clickword_uses_local_model_end_to_end(self):
        rec, im = _click_sample()
        boxes = [[b['x1'], b['y1'], b['x2'], b['y2']] for b in rec['boxes']]
        html = CLICK_HTML_TEMPLATE % {'src': _data_url(im, 'PNG'), 'words': ','.join(rec['words']),
                                      'boxes': json.dumps(boxes)}
        page, _ = self._open('click', html)
        with patch('rag.cnki_captcha._recognize_clickword_codex',
                   side_effect=AssertionError('本地模型应直接识别成功，不应调用 Codex')):
            self.assertTrue(cnki_captcha.solve_verification(page))
        self.assertIn('/kcms2/article/abstract', page.url)

    def test_solve_charword_uses_local_model_end_to_end(self):
        rec, im = _char_sample()
        html = CHAR_HTML_TEMPLATE % {'src': _data_url(im, 'JPEG')}
        page, state = self._open('char', html, checks=rec['text'])
        with patch('rag.cnki_captcha._recognize_charword_codex',
                   side_effect=AssertionError('本地模型应直接识别成功，不应调用 Codex')):
            self.assertTrue(cnki_captcha.solve_verification(page))
        self.assertEqual(state['texts'], [rec['text']])
        self.assertIn('/kcms2/article/abstract', page.url)


if __name__ == '__main__':
    unittest.main()
