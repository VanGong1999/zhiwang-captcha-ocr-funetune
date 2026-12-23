"""Robust per-glyph extraction: connected components + solid-color splitting.

Handles glyphs that touch/overlap (split by solid color) and near-identical glyph colors
(spatially separate components stay separate). Outputs all 4 glyph boxes/masks + template
predictions, and cross-checks against annotation boxes.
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


def label_components(mask):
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


def color_modes(cols, min_dist=18, min_count=15, k=4):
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


def fit_alpha(diff_pts, bg_pts, color):
    v = color - bg_pts
    denom = (v * v).sum(1) + 1e-3
    a = ((diff_pts * v).sum(1) / denom).clip(0, 1)
    err = np.abs(diff_pts - a[:, None] * v).max(1)
    return a, err


def extract_image(sid, arr):
    bg_name = BG_MAP[sid]["bg"]
    bg = BGS[bg_name]
    diff = arr - bg
    d = np.abs(diff).max(2)
    mask = d > 0
    comps = label_components(mask)
    pieces = []
    for pts in comps:
        ys = np.array([p[0] for p in pts]); xs = np.array([p[1] for p in pts])
        cols = arr[ys, xs]
        core = d[ys, xs] > 10
        cm = color_modes(cols[core] if core.sum() >= 20 else cols, min_dist=18, min_count=10)
        if len(cm) == 1:
            groups = [(cm[0], np.arange(len(ys)))]
        else:
            # assign pixels to nearest color mode via compositing fit
            diff_pts = diff[ys, xs]; bg_pts = bg[ys, xs]
            best_err = np.full(len(ys), 1e9, dtype=np.float32)
            best_k = np.full(len(ys), -1, dtype=np.int32)
            best_a = np.zeros(len(ys), dtype=np.float32)
            for k, c in enumerate(cm):
                a, err = fit_alpha(diff_pts, bg_pts, c)
                upd = (err < best_err) & (a > 0.06)
                best_err[upd] = err[upd]; best_k[upd] = k; best_a[upd] = a[upd]
            groups = []
            for k, c in enumerate(cm):
                sel = np.where(best_k == k)[0]
                if len(sel) >= 12:
                    groups.append((c, sel))
        for c, sel in groups:
            if len(sel) < 12:
                continue
            pys, pxs = ys[sel], xs[sel]
            a, err = fit_alpha(diff[pys, pxs], bg[pys, pxs], c)
            ok = (a > 0.06) & (err < 35)
            if ok.sum() < 10:
                continue
            a = np.where(ok, a, 0.0)
            pieces.append({"ys": pys[ok], "xs": pxs[ok], "a": a[ok], "color": c})
    # merge pieces: same color (dist<12) and close spatially (min dist <= 4)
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
        color = np.mean([pieces[i]["color"] for i in g], axis=0)
        x1, x2, y1, y2 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        amap = np.zeros((y2 - y1, x2 - x1), dtype=np.float32)
        amap[ys - y1, xs - x1] = np.maximum(amap[ys - y1, xs - x1], a)
        glyphs.append({"box": [x1, y1, x2, y2], "color": [int(v) for v in color], "px": int(len(xs)),
                       "alpha": amap})
    return {"id": sid, "bg": bg_name, "glyphs": glyphs}


def main():
    t0 = time.time()
    keys, Tn = build_templates()
    print("templates", Tn.shape, round(time.time() - t0, 1), flush=True)
    rows = [json.loads(l) for l in (DATASET / "annotations" / "clickword.jsonl").read_text().splitlines() if l.strip()]
    results, vecs, meta = [], [], []
    for ri, r in enumerate(rows):
        sid = r["id"]
        arr = np.asarray(Image.open(DATASET / "data" / sid / "image.png").convert("RGB")).astype(np.float32)
        res = extract_image(sid, arr)
        for gi, g in enumerate(res["glyphs"]):
            vec = to_grid(g.pop("alpha")).reshape(-1)
            vec /= np.linalg.norm(vec) + 1e-6
            vecs.append(vec); meta.append((ri, gi))
        results.append(res)
        if (ri + 1) % 1000 == 0:
            print(ri + 1, round(time.time() - t0, 1), flush=True)
    V = np.stack(vecs).astype(np.float32)
    n_tpl_per_char = 43830 // len(VOCAB)
    char_scores = np.zeros((len(V), len(VOCAB)), dtype=np.float16)
    bs = 512
    for i in range(0, len(V), bs):
        sim = V[i:i + bs] @ Tn.T
        char_scores[i:i + bs] = sim.reshape(len(sim), len(VOCAB), n_tpl_per_char).max(axis=2).astype(np.float16)
        for j in range(len(sim)):
            gi = i + j
            ri, li = meta[gi]
            top = np.argpartition(-sim[j], 5)[:5]
            top = top[np.argsort(-sim[j][top])]
            g = results[ri]["glyphs"][li]
            t = int(top[0])
            g["pred"] = keys[t][0]; g["angle"] = keys[t][1]; g["score"] = round(float(sim[j][t]), 4)
            g["top5"] = [(keys[int(x)][0], keys[int(x)][1], round(float(sim[j][int(x)]), 4)) for x in top]
    np.save(ROOT / "char_scores.npy", char_scores)
    (ROOT / "char_scores_vocab.json").write_text(json.dumps(VOCAB, ensure_ascii=False))
    print("char_scores", char_scores.shape, flush=True)
    # match annotation boxes
    stats = Counter()
    for r, res in zip(rows, results):
        for g in res["glyphs"]:
            bx = g["box"]
            best = None
            for j, b in enumerate(r["boxes"]):
                ix1, iy1 = max(bx[0], b["x1"]), max(bx[1], b["y1"])
                ix2, iy2 = min(bx[2], b["x2"]), min(bx[3], b["y2"])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                iom = inter / max(1, (bx[2] - bx[0]) * (bx[3] - bx[1]))
                if best is None or iom > best[0]:
                    best = (iom, j)
            g["ann_idx"] = best[1] if best and best[0] > 0.35 else None
            if g["ann_idx"] is not None:
                g["ann_char"] = r["boxes"][g["ann_idx"]]["char"]
                g["ann_ok"] = g["pred"] == g["ann_char"]
            else:
                g["ann_char"] = None; g["ann_ok"] = None
        stats[len(res["glyphs"])] += 1
    # drop top5? keep for debugging of mismatches only -> keep all (small)
    (ROOT / "glyphs6.jsonl").write_text("\n".join(json.dumps(g, ensure_ascii=False) for g in results) + "\n")
    print("done", len(results), "glyph counts", dict(stats), "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
