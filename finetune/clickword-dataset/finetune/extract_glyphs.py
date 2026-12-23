"""Recover all 4 glyph masks/boxes per collected image via exact background subtraction.

Outputs glyphs.jsonl with per-image background name + 4 glyph tight boxes, annotation char
labels where known (3 targets), and QC flags.
"""
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

DATASET = Path(__file__).resolve().parent.parent
BG_DIR = DATASET / "backgrounds"
BG_NAMES = ["bg6", "bg8", "bg9"]
BGS = {n: np.asarray(Image.open(BG_DIR / f"{n}.png").convert("RGB")).astype(np.int16) for n in BG_NAMES}
BG_MAP = json.loads((DATASET / "finetune" / "bg_map.json").read_text())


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
    return lab, comps


def min_dist_between(a, b):
    # a,b: arrays of (x,y)
    if len(a) > len(b):
        a, b = b, a
    # subsample if huge (not needed, small)
    d = ((a[:, None, :].astype(np.float32) - b[None, :, :].astype(np.float32)) ** 2).sum(-1)
    return float(np.sqrt(d.min()))


def extract_one(sid, row, thresh=10):
    bg_name = BG_MAP[sid]["bg"]
    arr = np.asarray(Image.open(DATASET / "data" / sid / "image.png").convert("RGB")).astype(np.int16)
    diff = np.abs(arr - BGS[bg_name]).max(2)
    mask = diff > thresh
    lab, comps = label_components(mask)
    H, W = mask.shape
    # annotation boxes
    ann = row["boxes"]
    n_ann = len(ann)
    ann_boxes = [(b["x1"], b["y1"], b["x2"], b["y2"], b["char"]) for b in ann]
    comp_pix = []
    for pts in comps:
        ys = np.array([p[0] for p in pts]); xs = np.array([p[1] for p in pts])
        comp_pix.append((ys, xs))
    # assign each component to annotated box with max pixel overlap
    assign = []
    for k, (ys, xs) in enumerate(comp_pix):
        counts = np.zeros(n_ann, dtype=np.int64)
        for j, (x1, y1, x2, y2, _) in enumerate(ann_boxes):
            inside = (xs >= x1 - 1) & (xs <= x2 + 1) & (ys >= y1 - 1) & (ys <= y2 + 1)
            counts[j] = inside.sum()
        best = int(counts.argmax())
        if counts[best] / max(1, len(xs)) >= 0.5:
            assign.append(best)
        else:
            assign.append(-1)
    glyph_comps = {j: [] for j in range(n_ann)}
    left = []
    for k, a in enumerate(assign):
        if a >= 0:
            glyph_comps[a].append(k)
        else:
            left.append(k)
    # group leftover comps into clusters by pixel distance <= 3
    left_clusters = []
    for k in left:
        ys, xs = comp_pix[k]
        placed = False
        for cl in left_clusters:
            all_ys = np.concatenate([comp_pix[c][0] for c in cl]); all_xs = np.concatenate([comp_pix[c][1] for c in cl])
            if min_dist_between(np.stack([xs, ys], 1), np.stack([all_xs, all_ys], 1)) <= 3.0:
                cl.append(k); placed = True; break
        if not placed:
            left_clusters.append([k])

    def bbox_of(ks):
        ys = np.concatenate([comp_pix[k][0] for k in ks]); xs = np.concatenate([comp_pix[k][1] for k in ks])
        # refine tight bbox using lower threshold around region? use same mask
        return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]

    glyphs = []
    flags = []
    for j in range(n_ann):
        ks = glyph_comps[j]
        if not ks:
            flags.append("ann_empty")
            glyphs.append({"box": [ann[j]["x1"], ann[j]["y1"], ann[j]["x2"], ann[j]["y2"]],
                           "char": ann[j]["char"], "src": "ann", "px": 0})
            continue
        bb = bbox_of(ks)
        ys = np.concatenate([comp_pix[k][0] for k in ks]); xs = np.concatenate([comp_pix[k][1] for k in ks])
        cols = arr[ys, xs]
        color = np.median(cols, 0).astype(int).tolist()
        glyphs.append({"box": bb, "char": ann[j]["char"], "src": "ann", "px": int(len(xs)), "color": color})
    for cl in left_clusters:
        bb = bbox_of(cl)
        ys = np.concatenate([comp_pix[k][0] for k in cl]); xs = np.concatenate([comp_pix[k][1] for k in cl])
        cols = arr[ys, xs]
        color = np.median(cols, 0).astype(int).tolist()
        glyphs.append({"box": bb, "char": None, "src": "decoy", "px": int(len(xs)), "color": color})
    if len(left_clusters) != 1:
        flags.append(f"decoy_clusters={len(left_clusters)}")
    return {"id": sid, "bg": bg_name, "glyphs": glyphs, "flags": flags, "mask_px": int(mask.sum())}


def main():
    rows = [json.loads(l) for l in (DATASET / "annotations" / "clickword.jsonl").read_text().splitlines() if l.strip()]
    t0 = time.time()
    out = []
    n_ok4 = 0
    flag_counts = {}
    for i, r in enumerate(rows):
        g = extract_one(r["id"], r)
        if len(g["glyphs"]) == 4 and not g["flags"]:
            n_ok4 += 1
        for f in g["flags"]:
            flag_counts[f] = flag_counts.get(f, 0) + 1
        out.append(g)
        if (i + 1) % 1000 == 0:
            print(i + 1, round(time.time() - t0, 1), "s", flush=True)
    (DATASET / "finetune" / "glyphs.jsonl").write_text("\n".join(json.dumps(g, ensure_ascii=False) for g in out) + "\n")
    print("done", len(out), "clean4", n_ok4, "flags", flag_counts, "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
