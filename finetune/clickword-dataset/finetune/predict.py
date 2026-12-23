#!/usr/bin/env python3
"""Clickword captcha solver inference CLI.

Usage:
  # single image + wordList (or --meta reading meta.json)
  python predict.py --image image.png --words 跳,屋,经
  python predict.py --meta /path/to/meta.json --image /path/to/image.png

  # batch over data dir (uses meta.json wordList + image.png)
  python predict.py --data-dir collector/data/clickword/2026-12-20 --out preds.jsonl --limit 100

Output: JSON with 3 click points in original 310x155 image coordinates (ordered as wordList),
plus boxes, assigned chars, confidence/margin and mode ("bg" exact segmentation or "detector").
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
import timm
from PIL import Image

from clickword_infer import (DetectorRunner, TemplateScorer, extract_glyphs_bg, load_bgs, match_background)
from data_cls import MEAN, ROOT, STD, crop_box, load_vocab, predict_probs, tta_probs


def load_classifiers(paths, dev):
    models = []
    for mp in paths:
        ckpt = torch.load(mp, map_location="cpu", weights_only=False)
        cfg = ckpt["cfg"]
        m = timm.create_model(cfg["arch"], pretrained=False, num_classes=cfg["num_classes"], drop_rate=cfg.get("drop", 0.2))
        m.load_state_dict(ckpt["state_dict"]); m.to(dev).eval()
        models.append(m)
    return models


def parse_words(s):
    if isinstance(s, list):
        return s
    for sep in [",", "，", " ", "\t", "|"]:
        if sep in s:
            ws = [w.strip() for w in s.split(sep) if w.strip()]
            break
    else:
        ws = list(s.strip())
    return ws


class Solver:
    def __init__(self, model_paths, detector_path=None, tta=False, template_weight=0.0,
                 min_conf=0.0, dev=None):
        self.dev = dev or torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.chars, self.stoi = load_vocab()
        self.models = load_classifiers(model_paths, self.dev)
        self.tta = tta
        self.template_weight = template_weight
        self.tpl = TemplateScorer() if template_weight > 0 else None
        self.bgs = load_bgs()
        self.det = DetectorRunner(detector_path, self.dev) if detector_path else None
        self.min_conf = min_conf

    def solve(self, im, words):
        arr = np.asarray(im.convert("RGB"))
        bg_name, frac = match_background(arr, self.bgs)
        glyphs = None
        if bg_name is not None:
            glyphs = extract_glyphs_bg(arr, self.bgs[bg_name])
            boxes = [g["box"] for g in glyphs]
            mode = "bg"
        elif self.det is not None:
            pb, sc = self.det.detect(im)
            boxes = [[float(v) for v in b] for b in pb]
            mode = "detector"
        else:
            return {"ok": False, "reason": "background_not_matched_and_no_detector", "words": words}
        if len(boxes) < 3:
            return {"ok": False, "reason": f"too_few_boxes:{len(boxes)}", "words": words, "mode": mode}
        crops = np.stack([crop_box(im, tuple(b), margin=0.15, out_size=64) for b in boxes])
        probs = None
        for m in self.models:
            pr = tta_probs(m, crops, self.dev) if self.tta else predict_probs(m, crops, self.dev)
            pr = pr.numpy()
            probs = pr if probs is None else probs + pr
        probs = probs / len(self.models)
        scores = np.log(np.clip(probs, 1e-9, 1.0))
        tsc = None
        if self.tpl is not None and mode == "bg":
            tsc = np.stack([self.tpl.score_alpha(g["alpha"]) for g in glyphs])
            scores = scores + self.template_weight * tsc
        w_idx = [self.stoi[w] for w in words]
        G = scores.shape[0]
        cands = []
        for perm in itertools.permutations(range(G), 3):
            cands.append((sum(float(scores[perm[k], w_idx[k]]) for k in range(3)), perm))
        cands.sort(key=lambda x: -x[0])
        scs = np.array([c[0] for c in cands]); post = np.exp(scs - scs.max()); post /= post.sum()
        best_sc, perm = cands[0]
        conf = float(post[0]); margin = float(best_sc - cands[1][0]) if len(cands) > 1 else 99.0
        clicks, out_boxes, out_chars = [], [], []
        for k in range(3):
            gi = perm[k]; b = boxes[gi]
            clicks.append([round(float((b[0] + b[2]) / 2.0), 2), round(float((b[1] + b[3]) / 2.0), 2)])
            out_boxes.append([round(float(v), 2) for v in b])
            top = int(probs[gi].argmax())
            out_chars.append(self.chars[top])
        return {"ok": conf >= self.min_conf, "mode": mode, "words": words, "clicks": clicks,
                "boxes": out_boxes, "chars": out_chars, "confidence": round(conf, 5),
                "margin": round(margin, 4),
                "glyph_probs": [[round(float(probs[gi, w_idx[k]]), 4) for k in range(3)] for gi in range(G)]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image")
    p.add_argument("--words", help="comma separated 3 chars")
    p.add_argument("--meta", help="meta.json path (reads response.data.wordList)")
    p.add_argument("--data-dir", help="batch: directory containing challenge subdirs")
    p.add_argument("--out", default=None)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--models", nargs="*", default=None)
    p.add_argument("--detector", default=None)
    p.add_argument("--tta", action="store_true")
    p.add_argument("--template-weight", type=float, default=1.0)
    p.add_argument("--min-conf", type=float, default=0.0)
    args = p.parse_args()
    model_paths = args.models
    if not model_paths:
        model_paths = sorted(str(x) for x in (ROOT / "models").glob("cls_*.pt"))
    det = args.detector if args.detector else str(ROOT / "models" / "det_best.pt")
    det = det if det and Path(det).exists() else None
    solver = Solver(model_paths, det, args.tta, args.template_weight, args.min_conf)

    if args.data_dir:
        d = Path(args.data_dir)
        subs = sorted([x for x in d.iterdir() if x.is_dir()])
        if args.limit:
            subs = subs[:args.limit]
        out_lines = []
        n_ok = 0
        for sub in subs:
            mp = sub / "meta.json"
            ip = sub / "image.png"
            if not mp.exists() or not ip.exists():
                continue
            meta = json.loads(mp.read_text())
            words = meta["response"]["data"]["wordList"]
            res = solver.solve(Image.open(ip).convert("RGB"), words)
            res["id"] = str(sub)
            out_lines.append(json.dumps(res, ensure_ascii=False))
            n_ok += bool(res.get("ok"))
        text = "\n".join(out_lines) + "\n"
        if args.out:
            Path(args.out).write_text(text)
        else:
            sys.stdout.write(text)
        print(f"# {n_ok}/{len(out_lines)} ok", file=sys.stderr)
        return
    words = parse_words(args.words) if args.words else None
    meta = json.loads(Path(args.meta).read_text()) if args.meta else None
    if meta and not words:
        words = meta["response"]["data"]["wordList"]
    if not args.image or not words:
        p.error("need --image and (--words or --meta), or --data-dir")
    res = solver.solve(Image.open(args.image).convert("RGB"), words)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
