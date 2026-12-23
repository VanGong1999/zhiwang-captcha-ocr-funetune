"""Color-based glyph separation from background subtraction + template matching.

Each glyph in AJ-Captcha is drawn with a solid random RGB color. After subtracting the
known background image, residual pixels can be attributed to glyph colors precisely even
when glyphs overlap/touch. We recover all 4 glyph boxes/masks and template-match them
against the 487x90 rendered font bank.
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parent
sys.path.insert(0, str(ROOT))
from synth import load_sprite_bank, load_vocab  # noqa: E402

BGN = ["bg6", "bg8", "bg9"]
BGS = {n: np.asarray(Image.open(DATASET / "backgrounds" / f"{n}.png").convert("RGB")).astype(np.float32) for n in BGN}
BG_MAP = json.loads((ROOT / "bg_map.json").read_text())
VOCAB = load_vocab()
STOI = {c: i for i, c in enumerate(VOCAB)}
S = 28


def to_grid(m):
    im = Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8)).resize((S, S), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def build_templates():
    bank = load_sprite_bank()
    keys, vecs = [], []
    for c in VOCAB:
        for a in range(-45, 45):
            sp = bank.get((c, a))
            if sp is None:
                continue
            keys.append((c, a))
            vecs.append(to_grid((sp[0] > 15).astype(np.float32)).reshape(-1))
    T = np.stack(vecs).astype(np.float32)
    Tn = T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-6)
    return keys, Tn


def top_colors(arr, bg, mask, k=4, min_dist=45, min_count=25):
    """Find up to k distinct solid glyph colors (exact RGB modes among residual pixels)."""
    cols = arr[mask].astype(np.int32)
    # quantize slightly to merge 1-level jitter, then refine by exact median
    q = (cols // 6)
    packed = q[:, 0] * 10000 + q[:, 1] * 100 + q[:, 2]
    cnt = Counter(packed.tolist())
    centers = []
    for p, n in cnt.most_common(400):
        if n < min_count:
            break
        r, g, b = (p // 10000) * 6 + 3, ((p // 100) % 100) * 6 + 3, (p % 100) * 6 + 3
        c = np.array([r, g, b], dtype=np.float32)
        if any(np.linalg.norm(c - o) < min_dist for o in centers):
            continue
        # refine using member pixels
        sel = (q[:, 0] == p // 10000) & (q[:, 1] == (p // 100) % 100) & (q[:, 2] == p % 100)
        c = np.median(cols[sel], axis=0).astype(np.float32)
        centers.append(c)
        if len(centers) >= k:
            break
    return centers


def split_by_color(arr, bg, centers):
    """Assign residual pixels to glyph colors via compositing model. Returns list of (alpha, px)."""
    diff = arr - bg  # (H,W,3)
    H, W, _ = diff.shape
    best_err = np.full((H, W), 1e9, dtype=np.float32)
    best_a = np.zeros((H, W), dtype=np.float32)
    best_k = np.full((H, W), -1, dtype=np.int32)
    for k, c in enumerate(centers):
        v = c - bg  # (H,W,3)
        denom = (v * v).sum(2) + 1e-3
        a = ((diff * v).sum(2) / denom).clip(0, 1)
        err = np.abs(diff - a[..., None] * v).max(2)
        upd = (err < best_err) & (a > 0.06)
        best_err[upd] = err[upd]
        best_a[upd] = a[upd]
        best_k[upd] = k
    # reject pixels poorly explained by any color
    valid = best_err < 35
    best_k[~valid] = -1
    out = []
    for k in range(len(centers)):
        m = best_k == k
        a = np.where(m, best_a, 0.0)
        ys, xs = np.where(a > 0.06)
        if len(xs) == 0:
            out.append(None)
            continue
        x1, x2, y1, y2 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        out.append((a[y1:y2, x1:x2].copy(), [x1, y1, x2, y2], len(xs)))
    return out


def main():
    t0 = time.time()
    keys, Tn = build_templates()
    print("templates", Tn.shape, "in", round(time.time() - t0, 1), "s", flush=True)
    rows = [json.loads(l) for l in (DATASET / "annotations" / "clickword.jsonl").read_text().splitlines() if l.strip()]
    results = []
    all_vecs = []
    meta = []
    n4 = 0
    stat_colors = Counter()
    for r in rows:
        sid = r["id"]
        bg = BGS[BG_MAP[sid]["bg"]]
        arr = np.asarray(Image.open(DATASET / "data" / sid / "image.png").convert("RGB")).astype(np.float32)
        d = np.abs(arr - bg).max(2)
        mask = d > 10
        centers = top_colors(arr, bg, mask, k=4)
        stat_colors[len(centers)] += 1
        parts = split_by_color(arr, bg, centers)
        glyphs = []
        for k, p in enumerate(parts):
            if p is None:
                continue
            alpha, box, px = p
            vec = to_grid(alpha).reshape(-1)
            vec = vec / (np.linalg.norm(vec) + 1e-6)
            all_vecs.append(vec)
            meta.append((len(results), len(glyphs)))
            glyphs.append({"box": box, "color": [int(x) for x in centers[k]], "px": int(px)})
        results.append({"id": sid, "bg": BG_MAP[sid]["bg"], "glyphs": glyphs, "ncolors": len(centers)})

    # batch template matching
    V = np.stack(all_vecs).astype(np.float32)
    sims = np.empty((len(V), len(keys)), dtype=np.float32)
    bs = 512
    for i in range(0, len(V), bs):
        sims[i:i + bs] = V[i:i + bs] @ Tn.T
    for gi, (ri, li) in enumerate(meta):
        top = np.argpartition(-sims[gi], 5)[:5]
        top = top[np.argsort(-sims[gi][top])]
        g = results[ri]["glyphs"][li]
        j = int(top[0])
        g["pred"] = keys[j][0]
        g["angle"] = keys[j][1]
        g["score"] = round(float(sims[gi][j]), 4)
        g["top5"] = [(keys[int(x)][0], keys[int(x)][1], round(float(sims[gi][int(x)]), 4)) for x in top]
    # annotate match to annotation boxes
    out = []
    for r, res in zip(rows, results):
        for g in res["glyphs"]:
            bx = g["box"]
            gc = ((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2)
            best = None
            for j, b in enumerate(r["boxes"]):
                # center distance & box overlap
                ac = ((b["x1"] + b["x2"]) / 2, (b["y1"] + b["y2"]) / 2)
                dist = ((gc[0] - ac[0]) ** 2 + (gc[1] - ac[1]) ** 2) ** 0.5
                ix1, iy1 = max(bx[0], b["x1"]), max(bx[1], b["y1"])
                ix2, iy2 = min(bx[2], b["x2"]), min(bx[3], b["y2"])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                area = max(1, (bx[2] - bx[0]) * (bx[3] - bx[1]))
                iom = inter / area
                if best is None or iom > best[0] or (iom == best[0] and dist < best[1]):
                    best = (iom, dist, j)
            g["ann_idx"] = best[2] if best and best[0] > 0.35 else None
            if g["ann_idx"] is not None:
                g["ann_char"] = r["boxes"][g["ann_idx"]]["char"]
                g["ann_ok"] = (g["pred"] == g["ann_char"])
            else:
                g["ann_char"] = None
                g["ann_ok"] = None
        out.append(res)
        if len(res["glyphs"]) == 4:
            n4 += 1
    (ROOT / "glyphs2.jsonl").write_text("\n".join(json.dumps(g, ensure_ascii=False) for g in out) + "\n")
    print("done", len(out), "with4", n4, "ncolors", dict(stat_colors), "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
