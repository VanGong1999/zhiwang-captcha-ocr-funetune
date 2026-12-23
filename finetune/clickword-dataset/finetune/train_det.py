"""Train class-agnostic CenterNet glyph detector (worker-free, on-GPU batch augmentation)."""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from timm.utils import ModelEmaV3

from data_cls import ROOT, SPLITS, load_corrected, image_path
from det_data import iou_matrix, load_synth_images
from det_model import GlyphDetector, build_targets, decode, focal_loss, IN_W, IN_H, SCALE

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--backbone", default="resnet18.a1_in1k")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--ema", type=float, default=0.998)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--synth-dir", default=str(ROOT / "synth_images"))
    p.add_argument("--synth-max", type=int, default=0)
    p.add_argument("--no-synth", action="store_true")
    p.add_argument("--limit-steps", type=int, default=0)
    p.add_argument("--no-amp", action="store_true")
    return p.parse_args()


args = None


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def load_real_split():
    recs = {r["id"]: r for r in load_corrected()}
    splits = json.loads(SPLITS.read_text())
    out = {}
    for split in ["train", "val", "test"]:
        items = []
        for sid in splits[split]:
            r = recs[sid]
            items.append({"id": sid, "path": str(image_path(sid)),
                          "boxes": np.array([g["box"] for g in r["glyphs"]], dtype=np.float32)})
        out[split] = items
    return out


def build_real_cache(items, cache_dir):
    cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    imgs_p = cache_dir / "det_real_imgs.npy"
    boxes_p = cache_dir / "det_real_boxes.npy"
    if not imgs_p.exists() or not boxes_p.exists():
        imgs = np.empty((len(items), 155, 310, 3), dtype=np.uint8)
        boxes = np.empty((len(items), 4, 4), dtype=np.float32)
        for i, it in enumerate(items):
            imgs[i] = np.asarray(Image.open(it["path"]).convert("RGB"))
            boxes[i] = it["boxes"]
        np.save(imgs_p, imgs); np.save(boxes_p, boxes)
    return np.load(imgs_p, mmap_mode="r"), np.load(boxes_p)


def preload_tensors(items):
    imgs = np.empty((len(items), 155, 310, 3), dtype=np.uint8)
    boxes = np.empty((len(items), 4, 4), dtype=np.float32)
    for i, it in enumerate(items):
        imgs[i] = np.asarray(Image.open(it["path"]).convert("RGB"))
        boxes[i] = it["boxes"]
    return torch.from_numpy(imgs), torch.from_numpy(boxes)


@torch.no_grad()
def evaluate(model, imgs_u8, boxes_all, dev, bs=32, thresh=0.15):
    model.eval()
    stats = {"gt": 0, "det": 0, "hit_iou50": 0, "hit_center": 0, "sample_all4": 0}
    ious, cerrs = [], []
    for i in range(0, len(boxes_all), bs):
        x = imgs_u8[i:i + bs].permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(IN_H, IN_W), mode="bilinear", align_corners=False)
        x = ((x - MEAN) / STD).to(dev)
        pred = [t.cpu() for t in model(x)]
        outs = decode(pred, topk=4, thresh=thresh, max_det=4)
        for b in range(len(outs)):
            gt = boxes_all[i + b].numpy()
            pb = outs[b]["boxes"].numpy()
            stats["gt"] += len(gt); stats["det"] += len(pb)
            M = iou_matrix(gt, pb)
            all4 = len(pb) == len(gt)
            for k in range(len(gt)):
                if M.shape[1] == 0:
                    all4 = False; continue
                j = int(M[k].argmax())
                ious.append(float(M[k, j]))
                stats["hit_iou50"] += float(M[k, j] >= 0.5)
                cx, cy = (pb[j, 0] + pb[j, 2]) / 2, (pb[j, 1] + pb[j, 3]) / 2
                inside = gt[k, 0] <= cx <= gt[k, 2] and gt[k, 1] <= cy <= gt[k, 3]
                stats["hit_center"] += float(inside)
                gx, gy = (gt[k, 0] + gt[k, 2]) / 2, (gt[k, 1] + gt[k, 3]) / 2
                cerrs.append(float(((cx - gx) ** 2 + (cy - gy) ** 2) ** 0.5))
                if not (M[k, j] >= 0.5):
                    all4 = False
            stats["sample_all4"] += float(all4)
    n = len(boxes_all)
    return {
        "recall_iou50": round(stats["hit_iou50"] / max(1, stats["gt"]), 5),
        "recall_center_in_box": round(stats["hit_center"] / max(1, stats["gt"]), 5),
        "sample_all4_iou50": round(stats["sample_all4"] / n, 5),
        "avg_iou": round(float(np.mean(ious)) if ious else 0, 4),
        "mean_center_err_px": round(float(np.mean(cerrs)) if cerrs else 0, 2),
        "avg_det": round(stats["det"] / n, 2),
    }


def main():
    global args
    args = parse_args()
    seed_all(args.seed)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    real = load_real_split()
    real_cache_dir = ROOT / "real_cache"
    tr_imgs, tr_boxes = build_real_cache(real["train"], real_cache_dir)
    va_imgs, va_boxes = preload_tensors(real["val"])
    te_imgs, te_boxes = preload_tensors(real["test"])
    synth = None
    if not args.no_synth:
        synth = load_synth_images(args.synth_dir, args.synth_max)
    n_real = len(tr_boxes)
    n_syn = synth["n"] if synth is not None else 0
    print(f"train real={n_real} synth={n_syn} val={len(va_boxes)} test={len(te_boxes)} device={dev}", flush=True)

    use_amp = (not args.no_amp) and dev.type == "mps"
    model = GlyphDetector(args.backbone, pretrained=True).to(dev)
    ema = ModelEmaV3(model, decay=args.ema, use_warmup=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = max(1, (n_real + n_syn) // args.bs)
    if args.limit_steps:
        steps_per_epoch = min(steps_per_epoch, args.limit_steps)
    total = args.epochs * steps_per_epoch
    warmup = min(2, max(1, args.epochs // 5)) * steps_per_epoch
    crit = nn.SmoothL1Loss(reduction="none", beta=0.1)
    out_dir = ROOT / "runs" / args.name; out_dir.mkdir(parents=True, exist_ok=True)
    cfg = vars(args)
    log, step, best = [], 0, (-1.0, -1.0)
    rng = np.random.RandomState(args.seed)

    for epoch in range(args.epochs):
        model.train(); t0 = time.time(); run = {"hm": 0.0, "wh": 0.0, "off": 0.0, "loss": 0.0}
        perm = rng.permutation(n_real + n_syn)[:steps_per_epoch * args.bs]
        for s in range(steps_per_epoch):
            idx = perm[s * args.bs:(s + 1) * args.bs]
            real_sel = idx[idx < n_real]
            syn_sel = idx[idx >= n_real] - n_real
            u8_parts, box_parts = [], []
            if len(real_sel):
                u8_parts.append(np.stack([np.asarray(tr_imgs[i]) for i in real_sel]))
                box_parts.append(np.asarray(tr_boxes[real_sel]))
            if len(syn_sel):
                u8_parts.append(np.stack([np.asarray(synth["imgs"][i]) for i in syn_sel]))
                box_parts.append(synth["boxes"][syn_sel])
            u8 = np.concatenate(u8_parts, 0)
            boxes_np = np.concatenate(box_parts, 0)
            B = len(u8)
            x = torch.from_numpy(u8).permute(0, 3, 1, 2).float() / 255.0
            # photometric augmentation on GPU
            gain = 0.88 + torch.rand(B, 1, 1, 1) * 0.24
            bias = (torch.rand(B, 1, 1, 1) * 2 - 1) * 0.06
            mask = (torch.rand(B, 1, 1, 1) < 0.7).float()
            x = x * (1 + mask * (gain - 1)) + mask * bias
            x = x.to(dev)
            if torch.rand(1).item() < 0.2:
                x = x * 0.8 + F.avg_pool2d(x, 3, stride=1, padding=1) * 0.2
            # small random noise
            x = x + (torch.rand(B, 1, 1, 1, device=dev) < 0.35).float() * torch.randn_like(x) * 0.025
            x = F.interpolate(x.clamp(0, 1), size=(IN_H, IN_W), mode="bilinear", align_corners=False)
            x = (x - MEAN.to(dev)) / STD.to(dev)
            with torch.autocast("mps", dtype=torch.bfloat16, enabled=use_amp):
                hm_p, wh_p, off_p = model(x)
                hm_t, wh_t, off_t, cmask = build_targets(list(boxes_np), hm_p.shape[-2:], dev)
                l_hm = focal_loss(hm_p.float(), hm_t.float())
                l_wh = (crit(wh_p.float(), wh_t) * cmask).sum() / cmask.sum().clamp_min(1.0)
                l_off = (crit(off_p.float(), off_t) * cmask).sum() / cmask.sum().clamp_min(1.0)
                loss = l_hm + l_wh + l_off
            scale = step / warmup if step < warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
            for g in opt.param_groups:
                g["lr"] = args.lr * scale
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); ema.update(model, step=step)
            run["hm"] += float(l_hm.detach()); run["wh"] += float(l_wh.detach()); run["off"] += float(l_off.detach()); run["loss"] += float(loss.detach())
            step += 1
        em = ema.module
        mv = evaluate(em, va_imgs, va_boxes, dev)
        entry = {"epoch": epoch, "loss": round(run["loss"] / steps_per_epoch, 4),
                 "hm": round(run["hm"] / steps_per_epoch, 4), "wh": round(run["wh"] / steps_per_epoch, 4),
                 "off": round(run["off"] / steps_per_epoch, 4), "sec": round(time.time() - t0, 1), **mv}
        key = (mv["sample_all4_iou50"], mv["recall_iou50"])
        if key > best:
            best = key
            torch.save({"cfg": cfg, "state_dict": em.state_dict(), "epoch": epoch, "val": mv}, out_dir / "best.pt")
        log.append(entry); print(json.dumps(entry), flush=True)
        (out_dir / "log.json").write_text(json.dumps({"cfg": cfg, "log": log}, indent=1))

    ckpt = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    m = GlyphDetector(args.backbone, pretrained=False); m.load_state_dict(ckpt["state_dict"]); m.to(dev).eval()
    tmetrics = evaluate(m, te_imgs, te_boxes, dev)
    summary = {"best_val": ckpt.get("val", {}), "test": tmetrics}
    print("SUMMARY", json.dumps(summary), flush=True)
    d = json.loads((out_dir / "log.json").read_text()); d["summary"] = summary
    (out_dir / "log.json").write_text(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
