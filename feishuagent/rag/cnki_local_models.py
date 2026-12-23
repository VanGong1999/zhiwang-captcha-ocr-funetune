"""知网验证码的本地微调模型推理（不依赖 torch，使用 onnxruntime + numpy + Pillow）。

- clickWord：背景差分精确分割（3 张固定底图）或 CenterNet 检测器 → 487 类 ResNet18 分类器
  + 字体模板得分融合 → 按 wordList 做全局最优匹配，返回原图坐标系的 3 个点击点。
- charWord：120×40 四位数字字符图 → 10 个 ResNet18 CV 折模型 ONNX 集成 → 4 位数字与联合置信度。

模型目录可用环境变量或 config/runtime.env 覆盖（环境变量优先）：
  CNKI_CLICKWORD_MODEL_DIR  默认 <repo>/finetune/clickword-dataset/finetune/models
  CNKI_CHARWORD_MODEL_DIR   默认 <repo>/finetune/charword-dataset/ocr-finetune/models/onnx
"""
import base64
import io
import itertools
import json
import math
import os
import threading
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

RUNTIME_ENV = Path(__file__).resolve().parents[1] / "config" / "runtime.env"


def _setting(name, default):
    # 知网浏览器子进程只继承少数环境变量，模型路径与阈值需能从 runtime.env 读到。
    value = os.environ.get(name)
    if not value and RUNTIME_ENV.is_file():
        from dotenv import dotenv_values
        value = dotenv_values(RUNTIME_ENV, interpolate=False).get(name)
    return value or default


_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CLICKWORD_MODEL_DIR = _REPO_ROOT / "finetune" / "clickword-dataset" / "finetune" / "models"
_DEFAULT_CHARWORD_MODEL_DIR = _REPO_ROOT / "finetune" / "charword-dataset" / "ocr-finetune" / "models" / "onnx"
CLICKWORD_MODEL_DIR = Path(_setting("CNKI_CLICKWORD_MODEL_DIR", str(_DEFAULT_CLICKWORD_MODEL_DIR)))
CHARWORD_MODEL_DIR = Path(_setting("CNKI_CHARWORD_MODEL_DIR", str(_DEFAULT_CHARWORD_MODEL_DIR)))

CLICKWORD_MIN_CONF = float(_setting("CNKI_CLICKWORD_MIN_CONF", "0.60"))
CLICKWORD_MIN_MARGIN = float(_setting("CNKI_CLICKWORD_MIN_MARGIN", "0.50"))
CHARWORD_MIN_CONF = float(_setting("CNKI_CHARWORD_MIN_CONF", "0.40"))

_CLICK_LOCK = threading.Lock()
_CHAR_LOCK = threading.Lock()
_CLICK_ENGINE = None
_CHAR_ENGINE = None


def _data_url_bytes(src):
    if isinstance(src, str) and src.startswith("data:") and "," in src:
        try:
            return base64.b64decode(src.split(",", 1)[1])
        except (ValueError, TypeError):
            return None
    return None


def _challenge_image(challenge):
    """Return the captcha image as PIL RGB at its original (width, height) size."""
    width = int(challenge.get("width") or 0)
    height = int(challenge.get("height") or 0)
    raw = _data_url_bytes(challenge.get("src"))
    im = None
    if raw:
        try:
            im = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception:
            im = None
    if im is None:
        scaled = challenge.get("scaled_image")
        if scaled:
            im = Image.open(io.BytesIO(scaled)).convert("RGB")
    if im is None:
        return None
    if width > 0 and height > 0 and im.size != (width, height):
        im = im.resize((width, height), Image.BILINEAR)
    return im


# ---------------------------------------------------------------------------
# clickWord
# ---------------------------------------------------------------------------

def _label_components(mask):
    H, W = mask.shape
    lab = np.zeros((H, W), dtype=np.int32)
    comps = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if lab[y0, x0]:
            continue
        idx = len(comps) + 1
        stack = [(y0, x0)]
        lab[y0, x0] = idx
        pts = []
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not lab[ny, nx]:
                        lab[ny, nx] = idx
                        stack.append((ny, nx))
        comps.append(pts)
    return comps


def _color_modes(cols, min_dist=18, min_count=10, k=4):
    if len(cols) == 0:
        return []
    q = cols.astype(np.int32) // 8
    packed = q[:, 0] * 10000 + q[:, 1] * 100 + q[:, 2]
    cnt = Counter(packed.tolist())
    centers = []
    for p, n in cnt.most_common(60):
        if n < min_count:
            break
        sel = (q[:, 0] == p // 10000) & (q[:, 1] == (p // 100) % 100) & (q[:, 2] == p % 100)
        c = np.median(cols[sel], axis=0).astype(np.float32)
        if any(np.linalg.norm(c - o) < min_dist for o in centers):
            continue
        centers.append(c)
        if len(centers) >= k:
            break
    if not centers:
        centers = [np.median(cols, axis=0).astype(np.float32)]
    return centers


def _fit_alpha(diff_pts, bg_pts, color):
    v = color - bg_pts
    denom = (v * v).sum(1) + 1e-3
    a = ((diff_pts * v).sum(1) / denom).clip(0, 1)
    err = np.abs(diff_pts - a[:, None] * v).max(1)
    return a, err


def _split_pieces(arr, bg, thresh=0):
    arr = arr.astype(np.float32)
    bgf = bg.astype(np.float32)
    diff = arr - bgf
    d = np.abs(diff).max(2)
    comps = _label_components(d > thresh)
    pieces = []
    for pts in comps:
        ys = np.array([p[0] for p in pts]); xs = np.array([p[1] for p in pts])
        cols = arr[ys, xs]
        core = d[ys, xs] > 10
        cm = _color_modes(cols[core] if core.sum() >= 20 else cols)
        if len(cm) <= 1:
            groups = [(cm[0] if cm else cols.mean(0), np.arange(len(ys)))]
        else:
            diff_pts = diff[ys, xs]; bg_pts = bgf[ys, xs]
            best_err = np.full(len(ys), 1e9, dtype=np.float32)
            best_k = np.full(len(ys), -1, dtype=np.int32)
            for k, c in enumerate(cm):
                a, err = _fit_alpha(diff_pts, bg_pts, c)
                upd = (err < best_err) & (a > 0.06)
                best_err[upd] = err[upd]; best_k[upd] = k
            groups = []
            for k, c in enumerate(cm):
                sel = np.where(best_k == k)[0]
                if len(sel) >= 12:
                    groups.append((c, sel))
        for c, sel in groups:
            if len(sel) < 12:
                continue
            pys, pxs = ys[sel], xs[sel]
            a, err = _fit_alpha(diff[pys, pxs], bgf[pys, pxs], c)
            ok = (a > 0.06) & (err < 35)
            if ok.sum() < 10:
                continue
            pieces.append({"ys": pys[ok], "xs": pxs[ok], "a": a[ok], "color": c})
    return pieces


def _merge_pieces(pieces):
    n = len(pieces)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(pieces[i]["color"] - pieces[j]["color"]) >= 12:
                continue
            d2 = ((pieces[i]["xs"][:, None] - pieces[j]["xs"][None, :]) ** 2 +
                  (pieces[i]["ys"][:, None] - pieces[j]["ys"][None, :]) ** 2).min()
            pi, pj = pieces[i], pieces[j]
            x1i, x2i = pi["xs"].min(), pi["xs"].max() + 1
            y1i, y2i = pi["ys"].min(), pi["ys"].max() + 1
            x1j, x2j = pj["xs"].min(), pj["xs"].max() + 1
            y1j, y2j = pj["ys"].min(), pj["ys"].max() + 1
            xov = min(x2i, x2j) - max(x1i, x1j)
            yov = min(y2i, y2j) - max(y1i, y1j)
            xgap = max(x1i, x1j) - min(x2i, x2j)
            ygap = max(y1i, y1j) - min(y2i, y2j)
            merge = (d2 <= 16) or (xov > 0.3 * min(x2i - x1i, x2j - x1j) and ygap <= 16) or \
                    (yov > 0.3 * min(y2i - y1i, y2j - y1j) and xgap <= 6)
            if merge:
                union(i, j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    glyphs = []
    for g in groups.values():
        ys = np.concatenate([pieces[i]["ys"] for i in g])
        xs = np.concatenate([pieces[i]["xs"] for i in g])
        a = np.concatenate([pieces[i]["a"] for i in g])
        x1, x2, y1, y2 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        amap = np.zeros((y2 - y1, x2 - x1), dtype=np.float32)
        amap[ys - y1, xs - x1] = np.maximum(amap[ys - y1, xs - x1], a)
        glyphs.append({"box": [x1, y1, x2, y2], "px": int(len(xs)), "alpha": amap})
    glyphs.sort(key=lambda g: -g["px"])
    return glyphs


def _match_background(arr_u8, bgs, tol=2, min_frac=0.85):
    arr = arr_u8.astype(np.int16)
    best = (0.0, None)
    for name, bg in bgs.items():
        if arr.shape != bg.shape:
            continue
        frac = float((np.abs(arr - bg).max(2) <= tol).mean())
        if frac > best[0]:
            best = (frac, name)
    return (best[1], best[0]) if best[0] >= min_frac else (None, best[0])


def _crop_box(im, box, margin=0.15, out_size=64):
    x1, y1, x2, y2 = box
    side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * margin)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    arr = np.asarray(im)
    H, W = arr.shape[:2]
    iw = max(1, int(round(side)))
    l = int(round(cx - side / 2.0))
    t = int(round(cy - side / 2.0))
    pad_l = max(0, -l); pad_t = max(0, -t)
    pad_r = max(0, l + iw - W); pad_b = max(0, t + iw - H)
    if pad_l or pad_t or pad_r or pad_b:
        arr = np.pad(arr, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="edge")
        l += pad_l; t += pad_t
    patch = arr[t:t + iw, l:l + iw]
    return np.asarray(Image.fromarray(patch).resize((out_size, out_size), Image.BILINEAR), dtype=np.uint8)


class _ClickwordEngine:
    def __init__(self, model_dir):
        self.dir = Path(model_dir)
        assets = self.dir / "assets"
        manifest = json.loads((self.dir / "onnx" / "manifest.json").read_text())
        self.vocab = json.loads((assets / "vocab.json").read_text())
        self.stoi = {c: i for i, c in enumerate(self.vocab)}
        self.mean = np.array(manifest["assets"]["mean"], dtype=np.float32)
        self.std = np.array(manifest["assets"]["std"], dtype=np.float32)
        self.bgs = {}
        for name in ["bg6", "bg8", "bg9"]:
            self.bgs[name] = np.asarray(Image.open(assets / f"{name}.png").convert("RGB")).astype(np.int16)
        self.tpl = np.load(assets / "template_matrix.npy").astype(np.float32)
        self.n_ang = int(manifest["assets"]["angles"])
        self.stride = int(manifest["assets"]["stride"])
        self.scale = float(manifest["assets"]["scale_orig_to_input"])
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.cls_sess = ort.InferenceSession(str(self.dir / manifest["classifier"]["file"]), sess_options=opts,
                                             providers=["CPUExecutionProvider"])
        self.cls_input = self.cls_sess.get_inputs()[0].name
        self.det_sess = ort.InferenceSession(str(self.dir / manifest["detector"]["file"]), sess_options=opts,
                                             providers=["CPUExecutionProvider"])
        self.det_input = self.det_sess.get_inputs()[0].name

    # --- classifier / template ---
    def _classify(self, im, boxes):
        crops = np.stack([_crop_box(im, tuple(b), margin=0.15, out_size=64) for b in boxes])
        x = crops.astype(np.float32).transpose(0, 3, 1, 2) / 255.0
        x = (x - self.mean.reshape(1, 3, 1, 1)) / self.std.reshape(1, 3, 1, 1)
        probs = self.cls_sess.run(None, {self.cls_input: x.astype(np.float32)})[0]
        return np.asarray(probs, dtype=np.float32)

    def _template_scores(self, alpha):
        a = np.asarray(alpha, dtype=np.float32)
        if a.size == 0 or a.max() <= 0:
            return np.zeros(len(self.vocab), dtype=np.float32)
        if a.max() <= 1.0:
            a = a * 255.0
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((28, 28), Image.BILINEAR)
        v = np.asarray(im, dtype=np.float32).reshape(-1) / 255.0
        v = v / (np.linalg.norm(v) + 1e-6)
        sim = self.tpl @ v
        return sim.reshape(len(self.vocab), self.n_ang).max(1)

    # --- detector fallback ---
    def _detect_boxes(self, im, width, height):
        IN_W, IN_H = 256, 128
        arr = np.asarray(im.resize((IN_W, IN_H), Image.BILINEAR), dtype=np.float32) / 255.0
        x = (arr - self.mean) / self.std
        x = x.transpose(2, 0, 1)[None].astype(np.float32)
        hm, wh, off = self.det_sess.run(None, {self.det_input: x})
        hm = 1.0 / (1.0 + np.exp(-hm[0, 0].astype(np.float32)))
        H, W = hm.shape
        pad = np.pad(hm, 1, mode="constant", constant_values=0.0)
        hmax = np.zeros_like(hm)
        for dy in range(3):
            for dx in range(3):
                hmax = np.maximum(hmax, pad[dy:dy + H, dx:dx + W])
        keep = (hm == hmax) * hm
        flat = keep.reshape(-1)
        idx = np.argsort(-flat)[:4]
        boxes = []
        for i in idx:
            score = float(flat[i])
            if score < 0.15 or len(boxes) >= 4:
                continue
            y, xx = divmod(int(i), W)
            cx = (xx + float(off[0, 0, y, xx])) * self.stride
            cy = (y + float(off[0, 1, y, xx])) * self.stride
            w = math.exp(float(wh[0, 0, y, xx]))
            h = math.exp(float(wh[0, 1, y, xx]))
            x1 = (cx - w / 2.0) / self.scale
            y1 = (cy - h / 2.0) / self.scale
            x2 = (cx + w / 2.0) / self.scale
            y2 = (cy + h / 2.0) / self.scale
            if width > 0 and height > 0 and (width, height) != (310, 155):
                x1 *= width / 310.0; x2 *= width / 310.0
                y1 *= height / 155.0; y2 *= height / 155.0
            boxes.append([x1, y1, x2, y2])
        return boxes

    def recognize(self, challenge):
        words = list(challenge.get("words") or [])
        if len(words) != 3 or any(w not in self.stoi for w in words):
            return None
        im = _challenge_image(challenge)
        if im is None:
            return None
        width, height = im.size
        arr = np.asarray(im)
        bg_name, _ = _match_background(arr, self.bgs)
        template_scores = None
        if bg_name is not None:
            glyphs = _merge_pieces(_split_pieces(arr, self.bgs[bg_name]))
            if len(glyphs) != 4:
                return None
            boxes = [g["box"] for g in glyphs]
            template_scores = np.stack([self._template_scores(g["alpha"]) for g in glyphs])
            mode = "bg"
        else:
            boxes = self._detect_boxes(im, width, height)
            if len(boxes) < 3:
                return None
            mode = "detector"
        probs = self._classify(im, boxes)
        scores = np.log(np.clip(probs, 1e-9, 1.0))
        if template_scores is not None and mode == "bg":
            scores = scores + 1.0 * template_scores
        w_idx = [self.stoi[w] for w in words]
        G = scores.shape[0]
        if G < 3:
            return None
        cands = []
        for perm in itertools.permutations(range(G), 3):
            cands.append((sum(float(scores[perm[k], w_idx[k]]) for k in range(3)), perm))
        cands.sort(key=lambda x: -x[0])
        scs = np.array([c[0] for c in cands], dtype=np.float64)
        post = np.exp(scs - scs.max()); post /= post.sum()
        best_sc, perm = cands[0]
        conf = float(post[0])
        margin = float(best_sc - cands[1][0]) if len(cands) > 1 else 99.0
        if conf < CLICKWORD_MIN_CONF or margin < CLICKWORD_MIN_MARGIN:
            return None
        points = []
        for k in range(3):
            b = boxes[perm[k]]
            points.append(((float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0))
        return points


def _get_click_engine():
    global _CLICK_ENGINE
    if _CLICK_ENGINE is None:
        with _CLICK_LOCK:
            if _CLICK_ENGINE is None:
                _CLICK_ENGINE = _ClickwordEngine(CLICKWORD_MODEL_DIR)
    return _CLICK_ENGINE


def recognize_clickword(challenge):
    """返回原图坐标系中按 wordList 顺序排列的 3 个点击点；失败返回 None。"""
    engine = _get_click_engine()
    points = engine.recognize(challenge)
    if not points:
        return None
    return points


# ---------------------------------------------------------------------------
# charWord
# ---------------------------------------------------------------------------

class _CharwordEngine:
    def __init__(self, model_dir):
        self.dir = Path(model_dir)
        manifest = json.loads((self.dir / "manifest.json").read_text())
        entries = [e for e in manifest if e.get("role") in ("cv_clean", "cv_screen")]
        if not entries:
            entries = manifest
        self.models = []
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        for e in entries:
            p = self.dir / e["file"]
            if not p.exists():
                continue
            sess = ort.InferenceSession(str(p), sess_options=opts, providers=["CPUExecutionProvider"])
            self.models.append((sess, sess.get_inputs()[0].name, int(e["h"]), int(e["w"])))
        if not self.models:
            raise FileNotFoundError("charword ONNX models not found")

    def recognize(self, challenge):
        im = _challenge_image(challenge)
        if im is None:
            return None
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
        probs = np.zeros((4, 10), dtype=np.float32)
        for sess, name, h, w in self.models:
            arr = np.asarray(im.resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0
            x = ((arr.transpose(2, 0, 1) - mean) / std)[None].astype(np.float32)
            probs += sess.run(None, {name: x})[0][0]
        probs /= len(self.models)
        idx = probs.argmax(-1)
        text = "".join(str(int(i)) for i in idx)
        conf = float(np.prod(probs.max(-1)))
        if conf < CHARWORD_MIN_CONF:
            return None
        return text


def _get_char_engine():
    global _CHAR_ENGINE
    if _CHAR_ENGINE is None:
        with _CHAR_LOCK:
            if _CHAR_ENGINE is None:
                _CHAR_ENGINE = _CharwordEngine(CHARWORD_MODEL_DIR)
    return _CHAR_ENGINE


def recognize_charword(challenge):
    """返回识别出的 4 位数字字符串；失败返回 None。"""
    return _get_char_engine().recognize(challenge)
