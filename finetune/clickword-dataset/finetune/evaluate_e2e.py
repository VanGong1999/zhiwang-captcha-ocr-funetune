"""End-to-end evaluation on held-out real split: detection + classification + wordList assignment."""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
import timm

from clickword_infer import DetectorRunner, assign_words, extract_glyphs_bg, load_bgs, match_background
from data_cls import ROOT, SPLITS, crop_box, load_corrected, load_vocab, predict_probs, tta_probs
from det_data import iou_matrix
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("--split", default="test")
p.add_argument("--models", nargs="*", default=[str(ROOT / "runs" / "cls2_r18_64" / "best.pt")])
p.add_argument("--tta", action="store_true")
p.add_argument("--template-weight", type=float, default=0.0)
p.add_argument("--template-only", action="store_true")
p.add_argument("--detector", default=None, help="path to detector best.pt for detector-mode eval")
p.add_argument("--out", default=str(ROOT / "reports" / "e2e_eval.json"))
p.add_argument("--limit", type=int, default=0)
args = p.parse_args()

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_classifier(paths, n_cls):
    models = []
    for mp in paths:
        ckpt = torch.load(mp, map_location="cpu", weights_only=False)
        cfg = ckpt["cfg"]
        m = timm.create_model(cfg["arch"], pretrained=False, num_classes=cfg["num_classes"], drop_rate=cfg.get("drop", 0.2))
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        models.append(m)
    return models


def main():
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    chars, stoi = load_vocab()
    splits = json.loads(SPLITS.read_text())
    recs = {r["id"]: r for r in load_corrected()}
    ids = splits[args.split][:args.limit] if args.limit else splits[args.split]
    rows = [recs[i] for i in ids]
    # template char scores for all glyphs in file order
    cs_all = np.load(ROOT / "char_scores.npy").astype(np.float32)
    cs_off = {}
    off = 0
    for l in (ROOT / "glyphs6.jsonl").read_text().splitlines():
        if not l.strip():
            continue
        d = json.loads(l); cs_off[d["id"]] = off; off += len(d["glyphs"])

    models = [] if args.template_only or not args.models else load_classifier(args.models, len(chars))
    if models:
        for m in models:
            m.to(dev)

    det = DetectorRunner(args.detector, dev) if args.detector else None
    bgs = load_bgs()
    results = []
    t0 = time.time()
    for r in rows:
        sid = r["id"]
        im = Image.open(ROOT.parent / "data" / sid / "image.png").convert("RGB")
        arr = np.asarray(im)
        words = r["words"]
        # GT: target boxes in word order
        gt_boxes = {k: r["boxes"][k] for k in range(3)}
        gt_glyphs = r["glyphs"]
        bg_name, frac = match_background(arr, bgs)
        if det is not None:
            boxes, scores = det.detect(im)
            boxes = [[float(v) for v in b] for b in boxes]
            src = "detector"
        elif bg_name is not None:
            gs = extract_glyphs_bg(arr, bgs[bg_name])
            boxes = [g["box"] for g in gs]
            src = "bg"
        else:
            boxes = []
            src = "none"
        # classifier probs on crops
        probs = []
        if len(boxes):
            crops = np.stack([crop_box(im, tuple(b), margin=0.15, out_size=64) for b in boxes])
            if models:
                acc = None
                for m in models:
                    pr = tta_probs(m, crops, dev) if args.tta else predict_probs(m, crops, dev)
                    acc = pr if acc is None else acc + pr
                probs = (acc / len(models)).numpy()
            if args.template_only or args.template_weight > 0:
                # template scores aligned to boxes: match extracted glyph order to record glyph order by box IoU
                rec_boxes = np.array([g["box"] for g in gt_glyphs], np.float32)
                cs = cs_all[cs_off[sid]:cs_off[sid] + len(gt_glyphs)]
                tsc = np.zeros((len(boxes), cs.shape[1]), np.float32)
                M = iou_matrix(np.array(boxes, np.float32), rec_boxes)
                for bi in range(len(boxes)):
                    if M.shape[1]:
                        j = int(M[bi].argmax())
                        if M[bi, j] > 0.5:
                            tsc[bi] = cs[j]
                if args.template_only:
                    scores_mat = tsc
                else:
                    scores_mat = np.log(np.clip(probs, 1e-9, 1)) + args.template_weight * tsc
            else:
                scores_mat = np.log(np.clip(probs, 1e-9, 1)) if len(probs) else np.zeros((0, len(chars)), np.float32)
        else:
            scores_mat = np.zeros((0, len(chars)), np.float32)

        if scores_mat.shape[0] >= 3:
            a = assign_words(np.exp(scores_mat - scores_mat.max(1, keepdims=True)) if args.template_only else np.exp(scores_mat),
                             words, stoi) if not args.template_only and args.template_weight == 0 and False else None
            # generic assignment on additive log-like scores
            w_idx = [stoi[w] for w in words]
            cands = []
            for perm in itertools.permutations(range(scores_mat.shape[0]), 3):
                sc = sum(float(scores_mat[perm[k], w_idx[k]]) for k in range(3))
                cands.append((sc, perm))
            cands.sort(key=lambda x: -x[0])
            scs = np.array([c[0] for c in cands]); post = np.exp(scs - scs.max()); post /= post.sum()
            best_sc, perm = cands[0]
            conf = float(post[0]); margin = float(best_sc - cands[1][0]) if len(cands) > 1 else 99.0
            pred_clicks = []
            for k in range(3):
                b = boxes[perm[k]]
                pred_clicks.append([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0])
        else:
            perm, conf, margin, pred_clicks = None, 0.0, -1.0, None
        # check clicks against GT boxes
        hit = [False, False, False]; dists = [None, None, None]
        if pred_clicks is not None:
            for k in range(3):
                b = gt_boxes[k]; cx, cy = pred_clicks[k]
                hit[k] = bool((b["x1"] <= cx <= b["x2"]) and (b["y1"] <= cy <= b["y2"]))
                dists[k] = float(((cx - (b["x1"] + b["x2"]) / 2) ** 2 + (cy - (b["y1"] + b["y2"]) / 2) ** 2) ** 0.5)
        results.append({"id": sid, "words": words, "src": src, "n_boxes": len(boxes), "perm": perm,
                        "conf": conf, "margin": margin, "hit": hit, "dists": dists,
                        "clicks": pred_clicks,
                        "gt_boxes": [[b["x1"], b["y1"], b["x2"], b["y2"]] for b in r["boxes"]]})
    n = len(results)
    all_hit = [h for r in results for h in r["hit"]]
    dists = [d for r in results for d in r["dists"] if d is not None]
    summary = {
        "split": args.split, "n": n, "time_sec": round(time.time() - t0, 1),
        "word_click_in_gt_box": round(float(np.mean(all_hit)), 5),
        "sample_3of3": round(float(np.mean([all(r["hit"]) for r in results])), 5),
        "n_boxes4": round(float(np.mean([r["n_boxes"] == 4 for r in results])), 5),
        "mean_dist_px": round(float(np.mean(dists)) if dists else -1, 2),
        "median_dist_px": round(float(np.median(dists)) if dists else -1, 2),
        "p95_dist_px": round(float(np.percentile(dists, 95)) if dists else -1, 2),
        "mean_conf": round(float(np.mean([r["conf"] for r in results])), 4),
        "min_conf": round(float(min(r["conf"] for r in results)), 4),
        "mean_margin": round(float(np.mean([r["margin"] for r in results])), 3),
    }
    failures = [r for r in results if not all(r["hit"])]
    summary["n_fail"] = len(failures)
    out = {"summary": summary, "failures": failures[:50], "rows": results}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False))
    if failures:
        print("first failures:", [(f["id"].split("/")[-1], f["words"], f["hit"], round(f["conf"], 3), round(f["margin"], 3), f["perm"]) for f in failures[:10]])


if __name__ == "__main__":
    main()
