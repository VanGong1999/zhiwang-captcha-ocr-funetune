"""Clickword captcha inference helpers: hybrid detection + 487-class classification +
wordList assignment.

Detection modes:
1) bg-exact: if the image matches one of the 3 known AJ-Captcha background images,
   background subtraction + solid-color segmentation recovers all 4 glyph boxes/masks
   pixel-exactly (and enables template score verification).
2) CenterNet detector (learned) fallback for changed/new backgrounds.
"""
import itertools
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data_cls import MEAN, STD, ROOT, crop_box, load_vocab
from det_model import IN_W, IN_H

DATASET = ROOT.parent
BG_DIR = DATASET / "backgrounds"
BG_NAMES = ["bg6", "bg8", "bg9"]


def load_bgs():
    return {n: np.asarray(Image.open(BG_DIR / f"{n}.png").convert("RGB")).astype(np.int16) for n in BG_NAMES}


def match_background(arr_u8, bgs, tol=2, min_frac=0.85):
    arr = arr_u8.astype(np.int16)
    best = (0.0, None)
    for name, bg in bgs.items():
        if arr.shape != bg.shape:
            continue
        frac = float((np.abs(arr - bg).max(2) <= tol).mean())
        if frac > best[0]:
            best = (frac, name)
    return (best[1], best[0]) if best[0] >= min_frac else (None, best[0])


def label_components(mask):
    H, W = mask.shape
    lab = np.zeros((H, W), dtype=np.int32)
    comps = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if lab[y0, x0]:
            continue
        idx = len(comps) + 1
        stack = [(y0, x0)]; lab[y0, x0] = idx; pts = []
        while stack:
            y, x = stack.pop(); pts.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not lab[ny, nx]:
                        lab[ny, nx] = idx; stack.append((ny, nx))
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


def extract_glyphs_bg(arr_u8, bg, thresh=0):
    """Exact segmentation using known background. Returns list of glyph dicts."""
    arr = arr_u8.astype(np.float32)
    bgf = bg.astype(np.float32)
    diff = arr - bgf
    d = np.abs(diff).max(2)
    mask = d > thresh
    comps = label_components(mask)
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
    n = len(pieces)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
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
            x1i, x2i = pi["xs"].min(), pi["xs"].max() + 1; y1i, y2i = pi["ys"].min(), pi["ys"].max() + 1
            x1j, x2j = pj["xs"].min(), pj["xs"].max() + 1; y1j, y2j = pj["ys"].min(), pj["ys"].max() + 1
            xov = min(x2i, x2j) - max(x1i, x1j); yov = min(y2i, y2j) - max(y1i, y1j)
            xgap = max(x1i, x1j) - min(x2i, x2j); ygap = max(y1i, y1j) - min(y2i, y2j)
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


def crops_from_boxes(im, boxes, out_size=64, margin=0.15):
    return np.stack([crop_box(im, (b[0], b[1], b[2], b[3]), margin=margin, out_size=out_size) for b in boxes])


class DetectorRunner:
    def __init__(self, ckpt_path, dev=None):
        from det_model import GlyphDetector, decode, IN_W, IN_H
        from det_data import MEAN as DM, STD as DS
        self.dev = dev or torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.cfg = ckpt["cfg"]
        self.model = GlyphDetector(self.cfg["backbone"], pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"]); self.model.to(self.dev).eval()
        self._decode = decode; self.MEAN = DM; self.STD = DS

    @torch.no_grad()
    def detect(self, im, thresh=0.15, topk=4):
        arr = np.asarray(im.resize((IN_W, IN_H), Image.BILINEAR), dtype=np.float32) / 255.0
        x = torch.from_numpy((arr - self.MEAN) / self.STD).permute(2, 0, 1)[None].to(self.dev)
        pred = [t.cpu() for t in self.model(x)]
        o = self._decode(pred, topk=topk, thresh=thresh, max_det=4)[0]
        return o["boxes"].numpy(), o["scores"].numpy()


def assign_words(probs, words, stoi, template_scores=None, template_weight=1.0, slice_prior=None):
    """probs: (G, C) numpy probs for G glyphs (G>=3); words: list of 3 chars.
    Returns dict: glyph_for_word (list of 3 indices), confidence, margin, all_scores."""
    G = probs.shape[0]
    w_idx = [stoi[w] for w in words]
    logp = np.log(np.clip(probs, 1e-9, 1.0))
    if template_scores is not None:
        logp = logp + template_weight * template_scores
    cands = []
    for perm in itertools.permutations(range(G), 3):
        s = sum(float(logp[perm[k], w_idx[k]]) for k in range(3))
        if slice_prior is not None and not (slice_prior[perm[0]] <= slice_prior[perm[1]] <= slice_prior[perm[2]]):
            continue
        cands.append((s, perm))
    if not cands:
        for perm in itertools.permutations(range(G), 3):
            s = sum(float(logp[perm[k], w_idx[k]]) for k in range(3))
            cands.append((s, perm))
    cands.sort(key=lambda x: -x[0])
    sc = np.array([c[0] for c in cands], dtype=np.float64)
    post = np.exp(sc - sc.max()); post /= post.sum()
    best_sc, best_perm = cands[0]
    second = cands[1][0] if len(cands) > 1 else -1e9
    return {"glyph_for_word": list(best_perm), "confidence": float(post[0]),
            "margin": float(best_sc - second), "score": float(best_sc)}


class TemplateScorer:
    """Rendered-font template matcher for clean glyph alpha masks (bg-exact mode)."""
    def __init__(self):
        import sys
        sys.path.insert(0, str(ROOT))
        from synth import load_sprite_bank
        self.vocab, _ = load_vocab()
        bank = load_sprite_bank()
        keys, T = [], []
        for ci, c in enumerate(self.vocab):
            for a in range(-45, 45):
                sp = bank.get((c, a))
                if sp is None:
                    continue
                keys.append((ci, a))
                alpha = sp[0]
                im = Image.fromarray((alpha > 15).astype(np.uint8) * 255).resize((28, 28), Image.BILINEAR)
                T.append((np.asarray(im, dtype=np.float32) / 255.0).reshape(-1))
        self.Tn = np.stack(T).astype(np.float32)
        self.Tn /= np.linalg.norm(self.Tn, axis=1, keepdims=True) + 1e-6
        self.keys = keys
        self.n_tpl = len(keys)
        self.n_ang = self.n_tpl // len(self.vocab)

    def score_alpha(self, alpha):
        a = np.asarray(alpha, dtype=np.float32)
        im = Image.fromarray(np.clip(a, 0, 1).astype(np.float32).__mul__(255).astype(np.uint8) if a.max() <= 1 else a.astype(np.uint8))
        im = im.resize((28, 28), Image.BILINEAR)
        v = (np.asarray(im, dtype=np.float32) / 255.0).reshape(-1)
        v = v / (np.linalg.norm(v) + 1e-6)
        sim = self.Tn @ v
        return sim.reshape(len(self.vocab), self.n_ang).max(1)
