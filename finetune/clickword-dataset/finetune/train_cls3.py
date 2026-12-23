"""Fast 487-class glyph classifier training: memmap crops + on-GPU batch augmentation.

No DataLoader workers (the machine is often under memory pressure; workers thrash swap).
Augmentation runs vectorized on MPS with grid_sample affine + color/noise ops.
"""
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
import timm
from timm.utils import ModelEmaV3

from data_cls import ROOT, SPLITS, load_corrected, load_real_crops, load_vocab, predict_probs, MEAN, STD

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--arch", default="resnet18.a1_in1k")
p.add_argument("--epochs", type=int, default=15)
p.add_argument("--bs", type=int, default=256)
p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--head-lr-mult", type=float, default=5.0)
p.add_argument("--wd", type=float, default=0.05)
p.add_argument("--smoothing", type=float, default=0.1)
p.add_argument("--drop", type=float, default=0.2)
p.add_argument("--ema", type=float, default=0.998)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--workers", type=int, default=0)
p.add_argument("--synth-dir", default=str(ROOT / "synth_crops"))
p.add_argument("--synth-max", type=int, default=0)
p.add_argument("--real-weight", type=int, default=1)
p.add_argument("--decoy-min", type=float, default=0.90)
p.add_argument("--no-synth", action="store_true")
p.add_argument("--no-decoy", action="store_true")
p.add_argument("--real-cache", default=str(ROOT / "real_cache"))
p.add_argument("--no-amp", action="store_true")
p.add_argument("--synth-per-epoch", type=int, default=0)
args = p.parse_args()

DEV_MEAN = torch.tensor(MEAN).view(1, 3, 1, 1)
DEV_STD = torch.tensor(STD).view(1, 3, 1, 1)


def build_model(arch, num_classes, pretrained=True, drop=0.2):
    return timm.create_model(arch, pretrained=pretrained, num_classes=num_classes, drop_rate=drop)


def group_sample_acc(probs, labels, sample_ids):
    pred = probs.argmax(-1).numpy()
    ok = (pred == labels)
    return float(ok.reshape(-1, 3).all(1).mean())


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def gpu_augment(x_u8, dev, rng):
    """x_u8: (B,3,64,64) uint8 on CPU -> augmented float normalized on dev."""
    B = x_u8.shape[0]
    x = x_u8.to(dev).float() / 255.0
    # per-sample affine via grid_sample
    ang = (torch.rand(B, generator=rng, device=dev) * 2 - 1) * math.radians(14)
    scale = 1.0 / (0.85 + torch.rand(B, generator=rng, device=dev) * 0.30)
    tx = (torch.rand(B, generator=rng, device=dev) * 2 - 1) * 0.16
    ty = (torch.rand(B, generator=rng, device=dev) * 2 - 1) * 0.16
    shear = (torch.rand(B, generator=rng, device=dev) * 2 - 1) * math.radians(6)
    cos, sin = torch.cos(ang), torch.sin(ang)
    # affine theta maps output -> input coords (grid_sample convention)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = cos * scale
    theta[:, 0, 1] = (-sin + torch.tan(shear)) * scale
    theta[:, 1, 0] = sin * scale
    theta[:, 1, 1] = cos * scale
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    # apply affine only to a random subset (p=0.85)
    x_aug = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    mask = (torch.rand(B, 1, 1, 1, device=dev) < 0.85).float()
    x = x * (1 - mask) + x_aug * mask
    # color jitter: per-sample per-channel gain/bias + saturation
    gain = 0.85 + torch.rand(B, 1, 1, 1, device=dev) * 0.30
    bias = (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.08
    cj = (torch.rand(B, 1, 1, 1, device=dev) < 0.8).float()
    x = x * (1 + cj * (gain - 1)) + cj * bias
    # saturation / grayscale
    gray = (x * torch.tensor([0.299, 0.587, 0.114], device=dev).view(1, 3, 1, 1)).sum(1, keepdim=True)
    sat = 0.6 + torch.rand(B, 1, 1, 1, device=dev) * 0.8
    sat = torch.where(torch.rand(B, 1, 1, 1, device=dev) < 0.75, sat, torch.ones_like(sat))
    x = gray + (x - gray) * sat
    gmask = (torch.rand(B, 1, 1, 1, device=dev) < 0.12).float()
    x = x * (1 - gmask) + gray * gmask
    # light blur on random subset via depthwise avg conv
    blur = F.avg_pool2d(x, 3, stride=1, padding=1)
    bmask = (torch.rand(B, 1, 1, 1, device=dev) < 0.2).float() * 0.7
    x = x * (1 - bmask) + blur * bmask
    # noise
    nmask = (torch.rand(B, 1, 1, 1, device=dev) < 0.3).float()
    x = x + nmask * torch.randn_like(x) * (torch.rand(B, 1, 1, 1, device=dev) * 0.03)
    x = x.clamp(0, 1)
    return (x - DEV_MEAN) / DEV_STD


def main():
    seed_all(args.seed)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    global DEV_MEAN, DEV_STD
    DEV_MEAN = DEV_MEAN.to(dev); DEV_STD = DEV_STD.to(dev)
    chars, stoi = load_vocab(); n_cls = len(chars)
    splits = json.loads(SPLITS.read_text())
    recs = load_corrected(); by_id = {r["id"]: r for r in recs}
    tr = [by_id[i] for i in splits["train"]]; va = [by_id[i] for i in splits["val"]]; te = [by_id[i] for i in splits["test"]]
    decoy_min = None if args.no_decoy else args.decoy_min
    tr_crops, tr_y, _ = load_real_crops(tr, stoi, include_decoy_min_score=decoy_min)
    va_crops, va_y, va_ids = load_real_crops(va, stoi)
    te_crops, te_y, te_ids = load_real_crops(te, stoi)
    cache = Path(args.real_cache); cache.mkdir(parents=True, exist_ok=True)
    rc_path = cache / f"train_crops_{'nodecoy' if decoy_min is None else str(decoy_min)}.npy"
    rl_path = cache / f"train_labels_{'nodecoy' if decoy_min is None else str(decoy_min)}.npy"
    if not rc_path.exists():
        np.save(rc_path, tr_crops); np.save(rl_path, tr_y)
    rc = np.load(rc_path); rl = np.load(rl_path)
    if not args.no_synth:
        sd = Path(args.synth_dir)
        syn_crops = np.load(sd / "crops.npy")
        syn_y = np.load(sd / "labels.npy")
        if args.synth_max and args.synth_max < len(syn_y):
            sp = sd / f"crops_sub{args.synth_max}_{args.seed}.npy"; lp = sd / f"labels_sub{args.synth_max}_{args.seed}.npy"
            if not sp.exists():
                sel = np.random.RandomState(args.seed).choice(len(syn_y), args.synth_max, replace=False)
                np.save(sp, np.ascontiguousarray(syn_crops[sel])); np.save(lp, syn_y[sel])
            syn_crops = np.load(sp); syn_y = np.load(lp)
    else:
        syn_crops = syn_y = None
    n_real = len(rl) * args.real_weight
    n_syn_pool = len(syn_y) if syn_y is not None else 0
    n_syn_ep = n_syn_pool if (not args.synth_per_epoch or args.synth_per_epoch >= n_syn_pool) else args.synth_per_epoch
    n_syn = n_syn_ep
    print(f"real train={len(rl)} (x{args.real_weight}) val={len(va_y)} test={len(te_y)} synth_pool={n_syn_pool} synth/epoch={n_syn_ep} classes={n_cls} device={dev}", flush=True)

    use_amp = (not args.no_amp) and dev.type == "mps"
    model = build_model(args.arch, n_cls, True, args.drop).to(dev)
    ema = ModelEmaV3(model, decay=args.ema, use_warmup=True)
    params = list(model.named_parameters())
    head = [prm for n, prm in params if any(k in n for k in ("head", "fc", "classifier"))]
    body = [prm for n, prm in params if not any(k in n for k in ("head", "fc", "classifier"))]
    opt = torch.optim.AdamW([{"params": body, "lr": args.lr}, {"params": head, "lr": args.lr * args.head_lr_mult}], weight_decay=args.wd)
    steps_per_epoch = max(1, (n_real + n_syn) // args.bs)
    total = args.epochs * steps_per_epoch
    warmup = min(3, max(1, args.epochs // 4)) * steps_per_epoch
    base_lrs = [g["lr"] for g in opt.param_groups]
    crit = nn.CrossEntropyLoss(label_smoothing=args.smoothing)
    out_dir = ROOT / "runs" / args.name; out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {**vars(args), "num_classes": n_cls}
    gen = torch.Generator(device=dev); gen.manual_seed(args.seed)
    best, log, step = -1.0, [], 0

    for epoch in range(args.epochs):
        model.train(); t0 = time.time(); run_loss = torch.zeros((), device=dev)
        rs = np.random.RandomState(args.seed + epoch)
        syn_pick = rs.permutation(n_syn_pool)[:n_syn_ep] if n_syn_ep > 0 else np.zeros(0, dtype=np.int64)
        perm = rs.permutation(n_real + n_syn_ep)
        all_real_idx = np.arange(len(rl)) if args.real_weight == 1 else np.tile(np.arange(len(rl)), args.real_weight)
        for s in range(steps_per_epoch):
            idx = perm[s * args.bs:(s + 1) * args.bs]
            real_sel = idx[idx < n_real]
            syn_sel = idx[idx >= n_real] - n_real
            parts, ys = [], []
            if len(real_sel):
                j = np.array([all_real_idx[t] for t in real_sel])
                parts.append(torch.from_numpy(np.ascontiguousarray(rc[j])).permute(0, 3, 1, 2))
                ys.append(torch.from_numpy(rl[j]).long())
            if len(syn_sel):
                sj = syn_pick[syn_sel]
                parts.append(torch.from_numpy(np.ascontiguousarray(syn_crops[sj])).permute(0, 3, 1, 2))
                ys.append(torch.from_numpy(syn_y[sj]).long())
            x_u8 = torch.cat(parts)
            y = torch.cat(ys).to(dev)
            order = torch.randperm(len(y), generator=gen, device=dev)
            x_u8 = x_u8[order.cpu()]
            y = y[order]
            x = gpu_augment(x_u8, dev, gen)
            scale = step / warmup if step < warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
            for g, base in zip(opt.param_groups, base_lrs):
                g["lr"] = base * scale
            with torch.autocast("mps", dtype=torch.bfloat16, enabled=use_amp):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); ema.update(model, step=step)
            run_loss += loss.detach().float(); step += 1
        dt = time.time() - t0
        run_loss_val = float(run_loss)
        em = ema.module.eval()
        vp = predict_probs(em, va_crops, dev)
        vacc = float((vp.argmax(1).numpy() == va_y).mean())
        v3 = group_sample_acc(vp, va_y, va_ids)
        entry = {"epoch": epoch, "loss": round(run_loss_val / steps_per_epoch, 4), "sec": round(dt, 1),
                 "val_acc": round(vacc, 5), "val_3of3": round(v3, 5)}
        if vacc > best:
            best = vacc
            torch.save({"cfg": cfg, "state_dict": em.state_dict(), "epoch": epoch}, out_dir / "best.pt")
            np.save(out_dir / "val_probs.npy", vp.numpy())
        log.append(entry); print(json.dumps(entry), flush=True)
        (out_dir / "log.json").write_text(json.dumps({"cfg": cfg, "log": log}, indent=1))

    ckpt = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    m = build_model(args.arch, n_cls, False, args.drop); m.load_state_dict(ckpt["state_dict"]); m.to(dev).eval()
    tp = predict_probs(m, te_crops, dev)
    tacc = float((tp.argmax(1).numpy() == te_y).mean()); t3 = group_sample_acc(tp, te_y, te_ids)
    np.save(out_dir / "test_probs.npy", tp.numpy())
    summary = {"best_val_acc": best, "test_acc": tacc, "test_3of3": t3}
    print("SUMMARY", json.dumps(summary), flush=True)
    d = json.loads((out_dir / "log.json").read_text()); d["summary"] = summary
    (out_dir / "log.json").write_text(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
